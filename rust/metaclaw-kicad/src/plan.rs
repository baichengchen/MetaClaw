//! The layout planner: the whitespace KiCad's writer would give a node at a place in the tree. It finds the
//! writer's state just before that place from the text already there, runs KiCad's layout over the node's
//! text from that state, and reads the whitespace back onto the node's parts.

use crate::doc::{Document, NodeId};
use crate::error::EditError;
use crate::layout::{LayoutState, prettify_from};
use crate::scan::{CLOSE, OPEN, is_ws, skip_ws};

/// Which whitespace of a node an assignment sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Field {
    Ws,
    CloseWs,
}

#[derive(Clone, Debug)]
pub(crate) struct Assign {
    pub(crate) node: NodeId,
    pub(crate) field: Field,
    pub(crate) value: String,
}

/// Counts the characters after the last line break of `s` into `acc`; true when `s` holds a line break.
fn back_str(s: &str, acc: &mut usize) -> bool {
    match s.as_bytes().iter().rposition(|&c| c == b'\n') {
        Some(k) => {
            *acc += s.len() - k - 1;
            true
        }
        None => {
            *acc += s.len();
            false
        }
    }
}

impl Document {
    /// Like `back_str` over the printed text of a node, without printing it.
    fn back_node(&self, id: NodeId, with_ws: bool, acc: &mut usize) -> bool {
        // The pieces of the node's printed text, last first, on an explicit stack (no recursion, so deeply
        // nested edited trees cannot overflow the stack).
        enum Piece {
            Node(NodeId, bool),
            Ws(NodeId),
            Open,
        }
        let mut stack = vec![Piece::Node(id, with_ws)];
        while let Some(piece) = stack.pop() {
            match piece {
                Piece::Open => *acc += 1,
                Piece::Ws(n) => {
                    if back_str(self.ws(n), acc) {
                        return true;
                    }
                }
                Piece::Node(n, with_ws) => {
                    if with_ws {
                        stack.push(Piece::Ws(n));
                    }
                    if let Some(raw) = self.raw(n) {
                        if back_str(raw, acc) {
                            return true;
                        }
                    } else if let Some(span) = self.span_text(n) {
                        if back_str(span, acc) {
                            return true;
                        }
                    } else {
                        *acc += 1;
                        if back_str(self.close_ws(n), acc) {
                            return true;
                        }
                        stack.push(Piece::Open);
                        stack.extend(self.children(n).into_iter().map(|k| Piece::Node(k, true)));
                    }
                }
            }
        }
        false
    }

    /// Whether the list opened last in text order inside `node` (itself when it has no child list) has the
    /// head `xy`; `None` for an atom. A pristine list is answered from its text when no quote follows its
    /// last parenthesis, so a large point list is not read for this.
    fn last_opened_is_xy(&self, node: NodeId) -> Option<bool> {
        if !self.is_list(node) {
            return None;
        }
        let mut list = node;
        loop {
            if let Some(span) = self.span_text(list)
                && let Some(at) = span.rfind('(')
                && !span[at..].contains('"')
            {
                let b = span.as_bytes();
                return Some(
                    span[at..].starts_with("(xy") && b.get(at + 3).is_some_and(|&c| is_ws(c)),
                );
            }
            match self
                .children(list)
                .into_iter()
                .rev()
                .find(|&c| self.is_list(c))
            {
                None => return Some(self.has_head(list, "xy")),
                Some(next) => list = next,
            }
        }
    }

    /// The state KiCad's writer is in just before child `index` of `parent`.
    pub(crate) fn state_before(&self, parent: NodeId, index: usize) -> LayoutState {
        let items = self.children(parent);
        let depth = self.depth_of(parent) + 1;
        let mut column = 0usize;
        let mut found = false;
        for &k in items[..index.min(items.len())].iter().rev() {
            if self.back_node(k, true, &mut column) {
                found = true;
                break;
            }
        }
        if !found {
            column += 1;
            let mut node = parent;
            loop {
                if back_str(self.ws(node), &mut column) {
                    break;
                }
                let Some(p) = self.parent(node) else { break };
                let idx = self.index_of(node).unwrap_or(0);
                let mut hit = false;
                for k in (0..idx).rev() {
                    if let Some(c) = self.child(p, k)
                        && self.back_node(c, true, &mut column)
                    {
                        hit = true;
                        break;
                    }
                }
                if hit {
                    break;
                }
                column += 1;
                node = p;
            }
        }
        let previous = if index > 0 {
            items.get(index - 1).copied()
        } else {
            None
        };
        let last = match previous {
            None => OPEN,
            Some(p) => match self.raw(p) {
                Some(raw) => raw.as_bytes().last().copied().unwrap_or(OPEN),
                None => CLOSE,
            },
        };
        let mut in_xy = None;
        for &k in items[..index.min(items.len())].iter().rev() {
            in_xy = self.last_opened_is_xy(k);
            if in_xy.is_some() {
                break;
            }
        }
        let in_xy = in_xy.unwrap_or_else(|| self.has_head(parent, "xy"));
        let mut multi_line = false;
        for &k in items[..index.min(items.len())].iter().rev() {
            if self.is_list(k) {
                break;
            }
            if self.ws(k).contains('\n') {
                multi_line = true;
                break;
            }
        }
        LayoutState {
            depth,
            column,
            last,
            in_xy,
            multi_line,
        }
    }

    /// The whitespace KiCad writes before a list's closing parenthesis, given the state after its last child.
    pub(crate) fn close_ws_after(&self, state: &LayoutState) -> String {
        if state.last == CLOSE || state.multi_line {
            let mut s = String::from(self.newline());
            s.extend(std::iter::repeat_n('\t', state.depth.saturating_sub(1)));
            s
        } else {
            String::new()
        }
    }

    /// Whether a list's closing whitespace is where KiCad puts it.
    pub(crate) fn close_is_kicad(&self, list: NodeId) -> bool {
        let state = self.state_before(list, self.len(list));
        self.close_ws(list) == self.close_ws_after(&state)
    }

    /// The leading whitespace KiCad gives a node whose bare text starts like `probe`, at child `index` of
    /// `parent` (before it is inserted there).
    pub(crate) fn planned_leading_ws(&self, parent: NodeId, index: usize, probe: &str) -> String {
        let mut state = self.state_before(parent, index);
        let text = prettify_from(probe, &mut state, self.newline());
        let end = skip_ws(text.as_bytes(), 0, text.len());
        text[..end].to_string()
    }

    /// The text KiCad would write for `node` as child `index` of `parent` (with its leading whitespace).
    pub fn planned_text(&self, parent: NodeId, index: usize, node: NodeId) -> String {
        let source = self.layout_source(node);
        let mut state = self.state_before(parent, index);
        prettify_from(&source, &mut state, self.newline())
    }

    fn layout_source(&self, node: NodeId) -> String {
        match self.raw(node) {
            Some(raw) => format!(" {raw}"),
            None => self.print_bare(node),
        }
    }

    /// Whitespace assignments that lay `node` out as KiCad would write it as child `index` of `parent`
    /// (before the node is inserted there). With `own` false the node keeps its own leading whitespace and
    /// only its inside is laid out. Lists inside `node` are materialised.
    pub(crate) fn plan_layout(
        &self,
        parent: NodeId,
        index: usize,
        node: NodeId,
        own: bool,
    ) -> Result<Vec<Assign>, EditError> {
        let text = self.planned_text(parent, index, node);
        let b = text.as_bytes();
        let mut out = Vec::new();
        let pos = skip_ws(b, 0, b.len());
        if own {
            self.push_assign(&mut out, node, Field::Ws, &text[..pos]);
        }
        let pos = self.assign(node, &text, pos, &mut out)?;
        if pos != text.len() {
            return Err(EditError::Layout(
                "the layout did not consume the node text".into(),
            ));
        }
        Ok(out)
    }

    fn push_assign(&self, out: &mut Vec<Assign>, node: NodeId, field: Field, value: &str) {
        let current = match field {
            Field::Ws => self.ws(node),
            Field::CloseWs => self.close_ws(node),
        };
        if current != value {
            out.push(Assign {
                node,
                field,
                value: value.to_string(),
            });
        }
    }

    /// Read the laid-out text back onto `node` (pre-order, with an explicit stack so deep trees cannot
    /// overflow the stack); returns the position after the node.
    fn assign(
        &self,
        node: NodeId,
        text: &str,
        pos: usize,
        out: &mut Vec<Assign>,
    ) -> Result<usize, EditError> {
        enum Step {
            Node(NodeId),
            Child(NodeId),
            Close(NodeId),
        }
        let b = text.as_bytes();
        let mut i = pos;
        let mut stack = vec![Step::Node(node)];
        while let Some(step) = stack.pop() {
            match step {
                Step::Child(child) => {
                    let start = i;
                    i = skip_ws(b, i, b.len());
                    self.push_assign(out, child, Field::Ws, &text[start..i]);
                    stack.push(Step::Node(child));
                }
                Step::Node(n) => {
                    if let Some(raw) = self.raw(n) {
                        if !text[i..].starts_with(raw) {
                            return Err(EditError::Layout(
                                "the layout text does not match an atom".into(),
                            ));
                        }
                        i += raw.len();
                        continue;
                    }
                    if b.get(i) != Some(&OPEN) {
                        return Err(EditError::Layout(
                            "the layout text does not match a list".into(),
                        ));
                    }
                    i += 1;
                    stack.push(Step::Close(n));
                    stack.extend(self.children(n).into_iter().rev().map(Step::Child));
                }
                Step::Close(n) => {
                    let start = i;
                    i = skip_ws(b, i, b.len());
                    self.push_assign(out, n, Field::CloseWs, &text[start..i]);
                    if b.get(i) != Some(&CLOSE) {
                        return Err(EditError::Layout(
                            "the layout text does not match a list end".into(),
                        ));
                    }
                    i += 1;
                }
            }
        }
        Ok(i)
    }
}
