//! Structural edits. Each one is applied at once and returns a `Change` that the document can revert and
//! apply again, restoring the exact text both ways. Edits keep the ids of untouched nodes, and a node that is
//! removed and put back is the same node.

use crate::doc::{Arena, Document, Kind, NONE, NodeId, Text, materialise};
use crate::error::EditError;
use crate::escape::{is_bare_symbol, quote_kicad_string};
use crate::journal::TopLevelEvent;
use crate::number::format_kicad_number;
use crate::plan::Field;
use crate::scan::is_atom_token;

/// How an inserted or replacing node is laid out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Layout {
    /// The node and everything inside it get the whitespace KiCad writes at the new place (lists inside it
    /// are materialised).
    #[default]
    Kicad,
    /// The node's text stays as it is; only its leading whitespace is chosen, for nodes already laid out for
    /// their depth (a point list from `pts_node`).
    Keep,
    /// The node keeps its leading whitespace too, for files with their own style (the two-space rows of
    /// library tables).
    Verbatim,
}

#[derive(Clone, Debug)]
pub(crate) enum Op {
    Ws {
        node: NodeId,
        before: Text,
        after: Text,
    },
    CloseWs {
        list: NodeId,
        before: Text,
        after: Text,
    },
    Raw {
        atom: NodeId,
        before: Text,
        after: Text,
    },
    Splice {
        list: NodeId,
        index: usize,
        removed: Vec<NodeId>,
        inserted: Vec<NodeId>,
    },
}

/// One applied edit (or several combined) that can be reverted and applied again on its document. A change
/// that is dropped cannot be undone: keep it, combine it, or hand it to `Recording::record`.
#[must_use = "an edit's Change is its undo; record it (Recording::edit / record) or keep it"]
#[derive(Clone, Debug)]
pub struct Change {
    doc: u64,
    ops: Vec<Op>,
    applied: bool,
    before: u64,
    after: u64,
}

impl Change {
    /// Whether the change is currently applied.
    pub fn is_applied(&self) -> bool {
        self.applied
    }

    /// Whether the change does nothing (an edit that set what was already there).
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// The id of the document the change belongs to.
    pub fn document(&self) -> u64 {
        self.doc
    }

    /// Several applied changes of one document as one: applied in order, reverted in reverse order.
    pub fn combine(changes: Vec<Change>) -> Result<Change, EditError> {
        let Some(first) = changes.first() else {
            return Ok(Change {
                doc: 0,
                ops: Vec::new(),
                applied: true,
                before: 0,
                after: 0,
            });
        };
        let doc = first.doc;
        let before = first.before;
        let after = changes.last().map_or(before, |c| c.after);
        let mut ops = Vec::new();
        for c in changes {
            if !c.applied {
                return Err(EditError::NotApplied);
            }
            if c.doc != doc && !c.ops.is_empty() {
                return Err(EditError::WrongDocument);
            }
            ops.extend(c.ops);
        }
        Ok(Change {
            doc,
            ops,
            applied: true,
            before,
            after,
        })
    }
}

/// Mark a list and its ancestors as changed so they print from their children.
fn touch(arena: &mut Arena, src: &[u8], pool: &[u8], list: NodeId) {
    let mut at = list.0;
    while let Some(node) = arena.nodes.get(at as usize).copied() {
        let Kind::List(slot) = node.kind else { return };
        if !arena.lists[slot as usize].pristine {
            return;
        }
        materialise(arena, src, pool, NodeId(at, arena.tag));
        arena.lists[slot as usize].pristine = false;
        if node.parent == NONE {
            return;
        }
        at = node.parent;
    }
}

impl Document {
    fn fresh_state(&mut self) -> u64 {
        let s = self.next_state;
        self.next_state += 1;
        s
    }

    /// Journal an edit inside `list` (the list whose own printed text changed).
    fn journal_list(&mut self, list: NodeId) {
        if list == self.root {
            self.journal.push(TopLevelEvent::Root);
            return;
        }
        let mut at = list;
        while let Some(p) = self.parent(at) {
            if p == self.root {
                self.journal.push(TopLevelEvent::Changed { node: at });
                return;
            }
            at = p;
        }
    }

    fn journal_node_ws(&mut self, node: NodeId) {
        match self.parent(node) {
            Some(p) if p == self.root => self.journal.push(TopLevelEvent::Changed { node }),
            Some(p) => self.journal_list(p),
            None if node == self.root => self.journal.push(TopLevelEvent::Root),
            None => {}
        }
    }

    fn touch(&mut self, list: NodeId) {
        let Document {
            arena, src, pool, ..
        } = self;
        touch(arena.get_mut(), src.as_bytes(), pool.as_bytes(), list);
    }

    fn run(&mut self, op: &Op, forward: bool) -> Result<(), EditError> {
        match op {
            Op::Ws {
                node,
                before,
                after,
            } => {
                let (expect, value) = if forward {
                    (*before, *after)
                } else {
                    (*after, *before)
                };
                let current = self.arena.get_mut().nodes[node.0 as usize].ws;
                self.check_text(current, expect)?;
                let n = &mut self.arena.get_mut().nodes[node.0 as usize];
                n.ws = value;
                let parent = n.parent;
                if parent != NONE {
                    self.touch(self.nid(parent));
                }
                self.journal_node_ws(*node);
            }
            Op::CloseWs {
                list,
                before,
                after,
            } => {
                let (expect, value) = if forward {
                    (*before, *after)
                } else {
                    (*after, *before)
                };
                self.ensure(*list);
                let slot = self.slot(*list).ok_or(EditError::NotAList)?;
                let current = self.arena.get_mut().lists[slot].close_ws;
                self.check_text(current, expect)?;
                self.touch(*list);
                self.arena.get_mut().lists[slot].close_ws = value;
                self.journal_list(*list);
            }
            Op::Raw {
                atom,
                before,
                after,
            } => {
                let (expect, value) = if forward {
                    (*before, *after)
                } else {
                    (*after, *before)
                };
                let Kind::Atom(current) = self.arena.get_mut().nodes[atom.0 as usize].kind else {
                    return Err(EditError::ForeignEdit);
                };
                self.check_text(current, expect)?;
                let n = &mut self.arena.get_mut().nodes[atom.0 as usize];
                n.kind = Kind::Atom(value);
                let parent = n.parent;
                if parent != NONE {
                    self.touch(self.nid(parent));
                    self.journal_list(self.nid(parent));
                }
            }
            Op::Splice {
                list,
                index,
                removed,
                inserted,
            } => {
                let (remove, insert) = if forward {
                    (removed, inserted)
                } else {
                    (inserted, removed)
                };
                self.ensure(*list);
                let slot = self.slot(*list).ok_or(EditError::NotAList)?;
                {
                    let a = self.arena.borrow();
                    let items = &a.lists[slot].children;
                    if *index + remove.len() > items.len()
                        || items[*index..*index + remove.len()] != remove[..]
                    {
                        return Err(EditError::ForeignEdit);
                    }
                    if insert
                        .iter()
                        .any(|n| a.nodes[n.0 as usize].parent != NONE || *n == self.root)
                    {
                        return Err(EditError::ForeignEdit);
                    }
                }
                self.touch(*list);
                let a = self.arena.get_mut();
                for n in remove {
                    a.nodes[n.0 as usize].parent = NONE;
                }
                let items = &mut a.lists[slot].children;
                items.splice(*index..*index + remove.len(), insert.iter().copied());
                let items = a.lists[slot].children.clone();
                for (k, c) in items.iter().enumerate().skip(*index) {
                    let n = &mut a.nodes[c.0 as usize];
                    n.parent = list.0;
                    n.index = k as u32;
                }
                if *list == self.root {
                    for (k, n) in remove.iter().enumerate() {
                        self.journal.push(TopLevelEvent::Removed {
                            node: *n,
                            index: index + k,
                        });
                    }
                    for (k, n) in insert.iter().enumerate() {
                        self.journal.push(TopLevelEvent::Inserted {
                            node: *n,
                            index: index + k,
                        });
                    }
                } else {
                    self.journal_list(*list);
                }
            }
        }
        Ok(())
    }

    /// A whitespace or atom text about to be replaced must be what the change saw; otherwise the tree was
    /// edited outside the change (an out-of-order revert, a dropped change) and replaying would corrupt it.
    fn check_text(&self, current: Text, expect: Text) -> Result<(), EditError> {
        if current == expect || self.text(current) == self.text(expect) {
            Ok(())
        } else {
            Err(EditError::ForeignEdit)
        }
    }

    /// Run `body`, which performs and records operations; on failure undo what it recorded.
    fn edit<F>(&mut self, body: F) -> Result<Change, EditError>
    where
        F: FnOnce(&mut Self, &mut Vec<Op>) -> Result<(), EditError>,
    {
        let mut ops = Vec::new();
        self.journal.begin();
        match body(self, &mut ops) {
            Ok(()) => {
                let before = self.state;
                if !ops.is_empty() {
                    self.state = self.fresh_state();
                }
                Ok(Change {
                    doc: self.id,
                    ops,
                    applied: true,
                    before,
                    after: self.state,
                })
            }
            Err(e) => {
                for op in ops.iter().rev() {
                    let _ = self.run(op, false);
                }
                Err(e)
            }
        }
    }

    fn rec(&mut self, ops: &mut Vec<Op>, op: Op) -> Result<(), EditError> {
        self.run(&op, true)?;
        ops.push(op);
        Ok(())
    }

    fn rec_ws(&mut self, ops: &mut Vec<Op>, node: NodeId, value: &str) -> Result<(), EditError> {
        let n = self.check_node(node)?;
        if self.text(n.ws) == value {
            return Ok(());
        }
        let after = self.intern(value)?;
        self.rec(
            ops,
            Op::Ws {
                node,
                before: n.ws,
                after,
            },
        )
    }

    fn rec_close_ws(
        &mut self,
        ops: &mut Vec<Op>,
        list: NodeId,
        value: &str,
    ) -> Result<(), EditError> {
        if self.close_ws(list) == value {
            return Ok(());
        }
        let slot = self.slot(list).ok_or(EditError::NotAList)?;
        let before = self.arena.get_mut().lists[slot].close_ws;
        let after = self.intern(value)?;
        self.rec(
            ops,
            Op::CloseWs {
                list,
                before,
                after,
            },
        )
    }

    fn rec_raw(&mut self, ops: &mut Vec<Op>, atom: NodeId, value: &str) -> Result<(), EditError> {
        let n = self.check_node(atom)?;
        let Kind::Atom(before) = n.kind else {
            return Err(EditError::NotAnAtom);
        };
        if self.text(before) == value {
            return Ok(());
        }
        let after = self.intern(value)?;
        self.rec(
            ops,
            Op::Raw {
                atom,
                before,
                after,
            },
        )
    }

    fn rec_splice(
        &mut self,
        ops: &mut Vec<Op>,
        list: NodeId,
        index: usize,
        remove: usize,
        inserted: Vec<NodeId>,
    ) -> Result<(), EditError> {
        let kids = self.children(list);
        let removed = kids
            .get(index..index + remove)
            .ok_or(EditError::IndexOutOfRange {
                index,
                len: kids.len(),
            })?;
        let op = Op::Splice {
            list,
            index,
            removed: removed.to_vec(),
            inserted,
        };
        self.rec(ops, op)
    }

    fn rec_assign(
        &mut self,
        ops: &mut Vec<Op>,
        assignments: Vec<crate::plan::Assign>,
    ) -> Result<(), EditError> {
        for a in assignments {
            match a.field {
                Field::Ws => self.rec_ws(ops, a.node, &a.value)?,
                Field::CloseWs => self.rec_close_ws(ops, a.node, &a.value)?,
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------------------------- apply / revert

    /// Apply a reverted change again (redo). The tree prints exactly as after the change was first made.
    pub fn apply(&mut self, change: &mut Change) -> Result<(), EditError> {
        if change.applied {
            return Err(EditError::AlreadyApplied);
        }
        if change.ops.is_empty() {
            change.applied = true;
            return Ok(());
        }
        if change.doc != self.id {
            return Err(EditError::WrongDocument);
        }
        self.journal.begin();
        for (k, op) in change.ops.iter().enumerate() {
            if let Err(e) = self.run(op, true) {
                for done in change.ops[..k].iter().rev() {
                    let _ = self.run(done, false);
                }
                return Err(e);
            }
        }
        self.state = if self.state == change.before {
            change.after
        } else {
            self.fresh_state()
        };
        change.applied = true;
        Ok(())
    }

    /// Undo a change; the tree prints exactly as before it.
    pub fn revert(&mut self, change: &mut Change) -> Result<(), EditError> {
        if !change.applied {
            return Err(EditError::NotApplied);
        }
        if change.ops.is_empty() {
            change.applied = false;
            return Ok(());
        }
        if change.doc != self.id {
            return Err(EditError::WrongDocument);
        }
        self.journal.begin();
        let n = change.ops.len();
        for (k, op) in change.ops.iter().enumerate().rev() {
            if let Err(e) = self.run(op, false) {
                for done in change.ops[k + 1..n].iter() {
                    let _ = self.run(done, true);
                }
                return Err(e);
            }
        }
        self.state = if self.state == change.after {
            change.before
        } else {
            self.fresh_state()
        };
        change.applied = false;
        Ok(())
    }

    /// Materialise every list inside `node` (itself included) and print them from their nodes from now on
    /// instead of their source spans. The text does not change, so this is no edit: no change, no journal
    /// entry, no dirty state. Tests use it to check printing from nodes.
    pub fn expand(&mut self, node: NodeId) {
        let mut stack = vec![node];
        while let Some(n) = stack.pop() {
            let Some(slot) = self.slot(n) else { continue };
            self.ensure(n);
            let a = self.arena.get_mut();
            a.lists[slot].pristine = false;
            stack.extend(a.lists[slot].children.iter().copied());
        }
        // A pristine ancestor would keep printing its span over the expanded node.
        if let Some(p) = self.parent(node) {
            self.touch(p);
        }
    }

    /// Whether the text differs from the last saved state (or from the parsed text if never saved).
    pub fn is_dirty(&self) -> bool {
        self.state != self.saved_state
    }

    /// Whether every edit ever applied has been reverted (the text is the parsed text).
    pub fn is_untouched(&self) -> bool {
        self.state == 0
    }

    /// Record the current text as saved; `is_dirty` is false until the next edit.
    pub fn mark_saved(&mut self) {
        self.saved_state = self.state;
    }

    // ------------------------------------------------------------------------------------- atoms

    fn atom_child(&self, list: NodeId, index: usize) -> Result<NodeId, EditError> {
        if !self.is_list(list) {
            return Err(if self.kind(list).is_some() {
                EditError::NotAList
            } else {
                EditError::UnknownNode
            });
        }
        let len = self.len(list);
        let c = self
            .child(list, index)
            .ok_or(EditError::IndexOutOfRange { index, len })?;
        if !self.is_atom(c) {
            return Err(EditError::NotAnAtom);
        }
        Ok(c)
    }

    /// Set an atom's source text (exactly one token).
    pub fn set_atom(&mut self, atom: NodeId, raw: &str) -> Result<Change, EditError> {
        if !self.is_atom(atom) {
            return Err(if self.kind(atom).is_some() {
                EditError::NotAnAtom
            } else {
                EditError::UnknownNode
            });
        }
        if !is_atom_token(raw) {
            return Err(EditError::NotOneAtom(raw.to_string()));
        }
        self.edit(|d, ops| d.rec_raw(ops, atom, raw))
    }

    /// Write a number as KiCad does (rounded to `decimals` places: 6 on boards, 4 in schematics, `None` for
    /// angles and other numbers that are not on a grid).
    pub fn set_number(
        &mut self,
        atom: NodeId,
        value: f64,
        decimals: Option<u32>,
    ) -> Result<Change, EditError> {
        let raw = format_kicad_number(value, decimals).ok_or(EditError::NotFinite(value))?;
        self.set_atom(atom, &raw)
    }

    /// Write a quoted string with KiCad's escaping.
    pub fn set_string(&mut self, atom: NodeId, value: &str) -> Result<Change, EditError> {
        self.set_atom(atom, &quote_kicad_string(value))
    }

    /// Write a bare symbol (`yes`, `smd`, ...).
    pub fn set_symbol(&mut self, atom: NodeId, name: &str) -> Result<Change, EditError> {
        if !is_bare_symbol(name) {
            return Err(EditError::NotBareSymbol(name.to_string()));
        }
        self.set_atom(atom, name)
    }

    /// `set_number` on child `index` of `list` (index 0 is the head).
    pub fn set_number_at(
        &mut self,
        list: NodeId,
        index: usize,
        value: f64,
        decimals: Option<u32>,
    ) -> Result<Change, EditError> {
        let a = self.atom_child(list, index)?;
        self.set_number(a, value, decimals)
    }

    /// `set_string` on child `index` of `list`.
    pub fn set_string_at(
        &mut self,
        list: NodeId,
        index: usize,
        value: &str,
    ) -> Result<Change, EditError> {
        let a = self.atom_child(list, index)?;
        self.set_string(a, value)
    }

    /// `set_symbol` on child `index` of `list`.
    pub fn set_symbol_at(
        &mut self,
        list: NodeId,
        index: usize,
        name: &str,
    ) -> Result<Change, EditError> {
        let a = self.atom_child(list, index)?;
        self.set_symbol(a, name)
    }

    // ------------------------------------------------------------------------------------- structure

    fn check_list(&self, list: NodeId) -> Result<(), EditError> {
        match self.kind(list) {
            Some(crate::doc::NodeKind::List) => Ok(()),
            Some(_) => Err(EditError::NotAList),
            None => Err(EditError::UnknownNode),
        }
    }

    fn check_detached(&self, node: NodeId) -> Result<(), EditError> {
        let n = self.check_node(node)?;
        if n.parent != NONE || node == self.root {
            return Err(EditError::AlreadyAttached);
        }
        Ok(())
    }

    fn check_not_inside(&self, parent: NodeId, node: NodeId) -> Result<(), EditError> {
        let mut at = Some(parent);
        while let Some(p) = at {
            if p == node {
                return Err(EditError::WouldContainItself);
            }
            at = self.parent(p);
        }
        Ok(())
    }

    fn fix_close(
        &mut self,
        ops: &mut Vec<Op>,
        list: NodeId,
        was_kicad: bool,
    ) -> Result<(), EditError> {
        if !was_kicad {
            return Ok(());
        }
        let state = self.state_before(list, self.len(list));
        let value = self.close_ws_after(&state);
        self.rec_close_ws(ops, list, &value)
    }

    /// Only the first child of a list can have empty leading whitespace. When a node is put in front of an
    /// atom that has none, the atom needs a separator or the two would run together into one token.
    fn separate_next(&mut self, ops: &mut Vec<Op>, next: Option<NodeId>) -> Result<(), EditError> {
        match next {
            Some(n) if self.is_atom(n) && self.ws(n).is_empty() => self.rec_ws(ops, n, " "),
            _ => Ok(()),
        }
    }

    fn layout_into(
        &mut self,
        ops: &mut Vec<Op>,
        parent: NodeId,
        index: usize,
        node: NodeId,
        layout: Layout,
    ) -> Result<(), EditError> {
        match layout {
            Layout::Kicad => {
                let plan = self.plan_layout(parent, index, node, true)?;
                self.rec_assign(ops, plan)
            }
            Layout::Verbatim => {
                if self.ws(node).is_empty() && self.is_atom(node) && index > 0 {
                    self.rec_ws(ops, node, " ")?;
                }
                Ok(())
            }
            Layout::Keep => {
                // The leading whitespace depends only on the place and on whether the node is a point, so a
                // small stand-in gets it without reading the node.
                let probe = match self.raw(node) {
                    Some(raw) => format!(" {raw}"),
                    None if self.has_head(node, "xy") => "(xy 0 0)".to_string(),
                    None => "(x)".to_string(),
                };
                let ws = self.planned_leading_ws(parent, index, &probe);
                self.rec_ws(ops, node, &ws)
            }
        }
    }

    /// Insert a detached node as child `index` of `parent` (index 0 is before the head).
    pub fn insert_child(
        &mut self,
        parent: NodeId,
        index: usize,
        node: NodeId,
        layout: Layout,
    ) -> Result<Change, EditError> {
        self.check_list(parent)?;
        self.check_detached(node)?;
        self.check_not_inside(parent, node)?;
        let len = self.len(parent);
        if index > len {
            return Err(EditError::IndexOutOfRange { index, len });
        }
        let at_end = index == len;
        let was_kicad = at_end && self.close_is_kicad(parent);
        self.edit(|d, ops| {
            d.layout_into(ops, parent, index, node, layout)?;
            let next = d.child(parent, index);
            d.separate_next(ops, next)?;
            d.rec_splice(ops, parent, index, 0, vec![node])?;
            if at_end {
                d.fix_close(ops, parent, was_kicad)?;
            }
            Ok(())
        })
    }

    /// Insert a detached node after the last child of `parent`.
    pub fn append_child(
        &mut self,
        parent: NodeId,
        node: NodeId,
        layout: Layout,
    ) -> Result<Change, EditError> {
        let len = self.len(parent);
        self.insert_child(parent, len, node, layout)
    }

    /// Remove child `index` of `parent`. When the removed node started a line and the next one continued it,
    /// the next one takes over the line start, so a run of points stays well formed. The removed node keeps
    /// its id and subtree (detached) for undo.
    pub fn remove_child(&mut self, parent: NodeId, index: usize) -> Result<Change, EditError> {
        self.check_list(parent)?;
        let len = self.len(parent);
        let removed = self
            .child(parent, index)
            .ok_or(EditError::IndexOutOfRange { index, len })?;
        let next = self.child(parent, index + 1);
        let at_end = index + 1 == len;
        let was_kicad = at_end && self.close_is_kicad(parent);
        let ws = self.ws(removed).to_string();
        self.edit(|d, ops| {
            d.rec_splice(ops, parent, index, 1, Vec::new())?;
            if let Some(next) = next {
                let next_ws = d.ws(next);
                if (ws.contains('\n') && !next_ws.contains('\n'))
                    || (index == 0 && d.is_atom(next) && !next_ws.contains('\n'))
                {
                    d.rec_ws(ops, next, &ws)?;
                }
            }
            if at_end {
                d.fix_close(ops, parent, was_kicad)?;
            }
            Ok(())
        })
    }

    /// Remove a node from its parent list.
    pub fn remove_node(&mut self, node: NodeId) -> Result<Change, EditError> {
        let parent = self.parent(node).ok_or(EditError::NotAttached)?;
        let index = self.index_of(node).ok_or(EditError::NotAttached)?;
        self.remove_child(parent, index)
    }

    /// Put a detached node in place of child `index`. The new node takes the old one's leading whitespace;
    /// with `Layout::Kicad` its inside is laid out for its depth.
    pub fn replace_child(
        &mut self,
        parent: NodeId,
        index: usize,
        node: NodeId,
        layout: Layout,
    ) -> Result<Change, EditError> {
        self.check_list(parent)?;
        self.check_detached(node)?;
        self.check_not_inside(parent, node)?;
        let len = self.len(parent);
        let old = self
            .child(parent, index)
            .ok_or(EditError::IndexOutOfRange { index, len })?;
        let at_end = index + 1 == len;
        let was_kicad = at_end && self.close_is_kicad(parent);
        let old_ws = self.ws(old).to_string();
        self.edit(|d, ops| {
            if layout != Layout::Verbatim {
                d.rec_ws(ops, node, &old_ws)?;
            } else if d.ws(node).is_empty()
                && index > 0
                && d.is_atom(node)
                && d.child(parent, index - 1).is_some_and(|p| d.is_atom(p))
            {
                d.rec_ws(ops, node, " ")?;
            }
            d.rec_splice(ops, parent, index, 1, Vec::new())?;
            if layout == Layout::Kicad {
                let plan = d.plan_layout(parent, index, node, false)?;
                d.rec_assign(ops, plan)?;
            }
            let next = d.child(parent, index);
            d.separate_next(ops, next)?;
            d.rec_splice(ops, parent, index, 0, vec![node])?;
            if at_end {
                d.fix_close(ops, parent, was_kicad)?;
            }
            Ok(())
        })
    }

    /// Replace a node in its parent list.
    pub fn replace_node(
        &mut self,
        old: NodeId,
        node: NodeId,
        layout: Layout,
    ) -> Result<Change, EditError> {
        let parent = self.parent(old).ok_or(EditError::NotAttached)?;
        let index = self.index_of(old).ok_or(EditError::NotAttached)?;
        self.replace_child(parent, index, node, layout)
    }

    /// Move child `index` of `from` to index `to_index` of `to` (counted after the removal); its layout
    /// follows the new place.
    pub fn move_child(
        &mut self,
        from: NodeId,
        index: usize,
        to: NodeId,
        to_index: usize,
        layout: Layout,
    ) -> Result<Change, EditError> {
        self.check_list(from)?;
        self.check_list(to)?;
        let len = self.len(from);
        let node = self
            .child(from, index)
            .ok_or(EditError::IndexOutOfRange { index, len })?;
        self.check_not_inside(to, node)?;
        let mut removal = self.remove_child(from, index)?;
        match self.insert_child(to, to_index, node, layout) {
            Ok(insertion) => Change::combine(vec![removal, insertion]),
            Err(e) => {
                self.revert(&mut removal)?;
                Err(e)
            }
        }
    }
}
