use std::fmt;

/// Text that could not be read as a KiCad s-expression. `offset` is a byte offset into the text that was
/// given, `line` counts from 1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    pub message: String,
    pub offset: usize,
    pub line: usize,
}

impl ParseError {
    pub(crate) fn at(message: impl Into<String>, text: &[u8], offset: usize) -> Self {
        let stop = offset.min(text.len());
        let line = 1 + text[..stop].iter().filter(|&&c| c == b'\n').count();
        ParseError {
            message: message.into(),
            offset,
            line,
        }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} (byte {}, line {})",
            self.message, self.offset, self.line
        )
    }
}

impl std::error::Error for ParseError {}

/// An edit, a command or a history step that was refused. A refused edit leaves the documents as they were.
#[derive(Clone, Debug, PartialEq)]
pub enum EditError {
    /// The id does not name a node of this document.
    UnknownNode,
    /// The node is an atom where a list is needed.
    NotAList,
    /// The node is a list where an atom is needed.
    NotAnAtom,
    /// A child index outside the list.
    IndexOutOfRange {
        index: usize,
        len: usize,
    },
    /// The node is already a child of a list (or is the root); remove or clone it first.
    AlreadyAttached,
    /// The node is not attached to a parent list.
    NotAttached,
    /// A list would be put inside itself or one of its descendants.
    WouldContainItself,
    /// The text is not exactly one atom (a bare token or one closed quoted string).
    NotOneAtom(String),
    /// The text cannot be written as a bare symbol.
    NotBareSymbol(String),
    /// KiCad cannot write this number (NaN or infinite).
    NotFinite(f64),
    /// The change was made on another document.
    WrongDocument,
    /// `apply` on a change that is applied, or `revert` on one that is not.
    AlreadyApplied,
    NotApplied,
    /// The tree changed outside this change since it was recorded; replaying it would corrupt the file.
    ForeignEdit,
    /// Text that was to become nodes did not parse.
    Parse(ParseError),
    /// A point list that could not be decoded or built.
    Points(String),
    /// The document's text storage would pass 2 GiB.
    TooLarge,
    /// No open document has this key.
    UnknownDocument(String),
    /// Nothing to undo or redo, or a group that is not open.
    History(String),
    /// A command's own refusal.
    Command(String),
    /// The layout planner could not lay the node out (an internal inconsistency; nothing was changed).
    Layout(String),
}

impl fmt::Display for EditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EditError::UnknownNode => write!(f, "the node does not belong to this document"),
            EditError::NotAList => write!(f, "the node is an atom, a list is needed"),
            EditError::NotAnAtom => write!(f, "the node is a list, an atom is needed"),
            EditError::IndexOutOfRange { index, len } => {
                write!(f, "index {index} is outside a list with {len} children")
            }
            EditError::AlreadyAttached => {
                write!(f, "the node is already in a list; remove or clone it first")
            }
            EditError::NotAttached => write!(f, "the node is not in a list"),
            EditError::WouldContainItself => write!(
                f,
                "a list cannot be put into itself or into one of its own descendants"
            ),
            EditError::NotOneAtom(raw) => write!(
                f,
                "{raw:?} is not one atom (a bare token or one closed quoted string)"
            ),
            EditError::NotBareSymbol(text) => {
                write!(f, "{text:?} cannot be written as a bare symbol")
            }
            EditError::NotFinite(v) => write!(f, "KiCad cannot write the number {v}"),
            EditError::WrongDocument => write!(f, "the change belongs to another document"),
            EditError::AlreadyApplied => write!(f, "the change is already applied"),
            EditError::NotApplied => write!(f, "the change is not applied"),
            EditError::ForeignEdit => write!(
                f,
                "the tree changed outside this change; it cannot be replayed"
            ),
            EditError::Parse(e) => write!(f, "{e}"),
            EditError::Points(m) => write!(f, "point list: {m}"),
            EditError::TooLarge => write!(f, "the document text would exceed 2 GiB"),
            EditError::UnknownDocument(k) => write!(f, "no open document {k:?}"),
            EditError::History(m) | EditError::Command(m) => write!(f, "{m}"),
            EditError::Layout(m) => write!(f, "layout: {m}"),
        }
    }
}

impl std::error::Error for EditError {}

impl From<ParseError> for EditError {
    fn from(e: ParseError) -> Self {
        EditError::Parse(e)
    }
}
