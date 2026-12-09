//! The JavaScript regular-expression subset used by the original schemas and
//! coordinate index, and WHATWG URL admission for the schema `uri` format.
use super::data::js_space;

#[derive(Clone, Debug)]
enum Node {
    Start,
    End,
    Boundary(bool),
    Any,
    Char(char),
    Class(bool, Vec<Item>),
    Group(Vec<Vec<Piece>>),
    Look(bool, Vec<Vec<Piece>>),
}
#[derive(Clone, Debug)]
enum Item {
    Range(char, char),
    Space(bool),
    Digit(bool),
    Word(bool),
}
#[derive(Clone, Debug)]
struct Piece {
    node: Node,
    min: usize,
    max: usize,
}
enum Escaped {
    Char(char),
    Item(Item),
    Boundary(bool),
}

/// Compiled pattern: anchors, `.`, `\b`, `\d\s\w` classes, bracket classes,
/// `(?:…)`, lookahead and greedy/lazy quantifiers. No backreferences or captures.
#[derive(Clone, Debug)]
pub struct Pattern {
    alternatives: Vec<Vec<Piece>>,
    fold: bool,
}

impl Pattern {
    /// `fold` is the non-Unicode `i` flag used by the coordinate index.
    pub fn new(source: &str, fold: bool) -> Result<Pattern, String> {
        let chars: Vec<char> = source.chars().collect();
        let mut parser = Parser {
            s: &chars,
            i: 0,
            depth: 0,
        };
        let alternatives = parser.alternation()?;
        if parser.i != chars.len() {
            return Err("Unmatched ) in pattern".into());
        }
        Ok(Pattern { alternatives, fold })
    }
    /// `RegExp.prototype.test` without the global flag.
    pub fn test(&self, text: &str) -> bool {
        let t: Vec<char> = text.chars().collect();
        (0..=t.len()).any(|start| !self.alts(&self.alternatives, &t, start).is_empty())
    }
    fn alts(&self, alts: &[Vec<Piece>], t: &[char], start: usize) -> Vec<usize> {
        let mut out = vec![];
        for seq in alts {
            out.extend(self.seq(seq, t, vec![start]));
        }
        out.sort_unstable();
        out.dedup();
        out
    }
    fn seq(&self, seq: &[Piece], t: &[char], mut positions: Vec<usize>) -> Vec<usize> {
        for piece in seq {
            if positions.is_empty() {
                break;
            }
            positions = self.piece(piece, t, &positions);
        }
        positions
    }
    // Set-of-end-positions matching: exact for `test`, which only asks whether a match exists.
    fn piece(&self, p: &Piece, t: &[char], starts: &[usize]) -> Vec<usize> {
        let mut visited = vec![false; t.len() + 1];
        let mut result = vec![];
        if p.min == 0 {
            for &s in starts {
                if !visited[s] {
                    visited[s] = true;
                    result.push(s);
                }
            }
        }
        let mut frontier = starts.to_vec();
        let mut count = 0;
        while count < p.max && !frontier.is_empty() {
            count += 1;
            let mut next = vec![];
            for &q in &frontier {
                next.extend(self.node(&p.node, t, q));
            }
            next.sort_unstable();
            next.dedup();
            if count >= p.min {
                next.retain(|&q| !visited[q]);
                for &q in &next {
                    visited[q] = true;
                    result.push(q);
                }
            }
            frontier = next;
        }
        result.sort_unstable();
        result
    }
    fn node(&self, node: &Node, t: &[char], p: usize) -> Vec<usize> {
        let one = |ok: bool| if ok { vec![p + 1] } else { vec![] };
        let here = |ok: bool| if ok { vec![p] } else { vec![] };
        match node {
            Node::Start => here(p == 0),
            Node::End => here(p == t.len()),
            Node::Boundary(want) => {
                let before = p > 0 && word(t[p - 1]);
                let after = p < t.len() && word(t[p]);
                here((before != after) == *want)
            }
            Node::Any => one(p < t.len() && !matches!(t[p], '\n' | '\r' | '\u{2028}' | '\u{2029}')),
            Node::Char(c) => one(p < t.len() && self.same(t[p], *c)),
            Node::Class(negated, items) => one(p < t.len() && self.class(items, t[p]) != *negated),
            Node::Group(alts) => self.alts(alts, t, p),
            Node::Look(positive, alts) => here(self.alts(alts, t, p).is_empty() != *positive),
        }
    }
    fn same(&self, a: char, b: char) -> bool {
        a == b || (self.fold && canonical(a) == canonical(b))
    }
    fn class(&self, items: &[Item], c: char) -> bool {
        let test = |c: char| {
            items.iter().any(|item| match item {
                Item::Range(lo, hi) => (*lo..=*hi).contains(&c),
                Item::Space(want) => js_space(c) == *want,
                Item::Digit(want) => c.is_ascii_digit() == *want,
                Item::Word(want) => word(c) == *want,
            })
        };
        test(c)
            || (self.fold
                && [canonical(c), c.to_lowercase().next().unwrap_or(c)]
                    .into_iter()
                    .any(|v| canonical(v) == canonical(c) && test(v)))
    }
}

fn word(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}
// Non-Unicode `i` canonicalization: simple uppercase, never mapping non-ASCII to ASCII.
fn canonical(c: char) -> char {
    let mut upper = c.to_uppercase();
    match (upper.next(), upper.next()) {
        (Some(u), None) if !((c as u32) >= 128 && (u as u32) < 128) => u,
        _ => c,
    }
}

struct Parser<'a> {
    s: &'a [char],
    i: usize,
    depth: usize,
}
impl Parser<'_> {
    fn peek(&self) -> Option<char> {
        self.s.get(self.i).copied()
    }
    fn eat(&mut self, text: &str) -> bool {
        let n = text.chars().count();
        if self.s.len() >= self.i + n && self.s[self.i..self.i + n].iter().copied().eq(text.chars()) {
            self.i += n;
            true
        } else {
            false
        }
    }
    fn alternation(&mut self) -> Result<Vec<Vec<Piece>>, String> {
        let mut alts = vec![self.sequence()?];
        while self.eat("|") {
            alts.push(self.sequence()?);
        }
        Ok(alts)
    }
    fn sequence(&mut self) -> Result<Vec<Piece>, String> {
        let mut out = vec![];
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            let node = self.atom()?;
            let (min, max) = self.quantifier()?;
            if (min, max) != (1, 1)
                && matches!(node, Node::Start | Node::End | Node::Boundary(_) | Node::Look(..))
            {
                return Err("Nothing to repeat in pattern".into());
            }
            out.push(Piece { node, min, max });
        }
        Ok(out)
    }
    fn number(&mut self) -> Option<usize> {
        let start = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
        }
        if self.i == start || self.i - start > 6 {
            return None;
        }
        self.s[start..self.i].iter().collect::<String>().parse().ok()
    }
    fn quantifier(&mut self) -> Result<(usize, usize), String> {
        let bounds = match self.peek() {
            Some('*') => (0, usize::MAX),
            Some('+') => (1, usize::MAX),
            Some('?') => (0, 1),
            Some('{') => {
                self.i += 1;
                let min = self.number().ok_or("Invalid pattern quantifier")?;
                let max = if self.eat(",") {
                    if self.peek() == Some('}') {
                        usize::MAX
                    } else {
                        self.number().ok_or("Invalid pattern quantifier")?
                    }
                } else {
                    min
                };
                if self.peek() != Some('}') || max < min {
                    return Err("Invalid pattern quantifier".into());
                }
                (min, max)
            }
            _ => return Ok((1, 1)),
        };
        self.i += 1;
        self.eat("?");
        if matches!(self.peek(), Some('*' | '+' | '?' | '{')) {
            return Err("Nothing to repeat in pattern".into());
        }
        Ok(bounds)
    }
    fn atom(&mut self) -> Result<Node, String> {
        let c = self.peek().ok_or("Unexpected end of pattern")?;
        self.i += 1;
        Ok(match c {
            '^' => Node::Start,
            '$' => Node::End,
            '.' => Node::Any,
            '(' => {
                self.depth += 1;
                if self.depth > 16 {
                    return Err("Pattern nesting is too deep".into());
                }
                let look = if self.eat("?:") {
                    None
                } else if self.eat("?=") {
                    Some(true)
                } else if self.eat("?!") {
                    Some(false)
                } else if self.peek() == Some('?') {
                    return Err("Unsupported pattern group".into());
                } else {
                    None
                };
                let alts = self.alternation()?;
                if !self.eat(")") {
                    return Err("Unterminated pattern group".into());
                }
                self.depth -= 1;
                match look {
                    Some(positive) => Node::Look(positive, alts),
                    None => Node::Group(alts),
                }
            }
            '[' => self.class()?,
            '\\' => match self.escape()? {
                Escaped::Char(c) => Node::Char(c),
                Escaped::Item(item) => Node::Class(false, vec![item]),
                Escaped::Boundary(b) => Node::Boundary(b),
            },
            '*' | '+' | '?' | '{' | '}' | ']' | ')' => {
                return Err("Invalid pattern syntax".into());
            }
            c => Node::Char(c),
        })
    }
    fn escape(&mut self) -> Result<Escaped, String> {
        let c = self.peek().ok_or("Trailing backslash in pattern")?;
        self.i += 1;
        Ok(match c {
            'd' => Escaped::Item(Item::Digit(true)),
            'D' => Escaped::Item(Item::Digit(false)),
            's' => Escaped::Item(Item::Space(true)),
            'S' => Escaped::Item(Item::Space(false)),
            'w' => Escaped::Item(Item::Word(true)),
            'W' => Escaped::Item(Item::Word(false)),
            'b' => Escaped::Boundary(true),
            'B' => Escaped::Boundary(false),
            'n' => Escaped::Char('\n'),
            'r' => Escaped::Char('\r'),
            't' => Escaped::Char('\t'),
            'f' => Escaped::Char('\u{c}'),
            'v' => Escaped::Char('\u{b}'),
            '0' if !self.peek().is_some_and(|d| d.is_ascii_digit()) => Escaped::Char('\0'),
            c if "^$\\.*+?()[]{}|/-".contains(c) => Escaped::Char(c),
            _ => return Err("Unsupported pattern escape".into()),
        })
    }
    fn class(&mut self) -> Result<Node, String> {
        let negated = self.eat("^");
        let mut items = vec![];
        loop {
            let c = self.peek().ok_or("Unterminated pattern class")?;
            self.i += 1;
            if c == ']' {
                break;
            }
            let low = if c == '\\' {
                match self.escape()? {
                    Escaped::Char(c) => Item::Range(c, c),
                    Escaped::Item(item) => item,
                    Escaped::Boundary(true) => Item::Range('\u{8}', '\u{8}'),
                    Escaped::Boundary(false) => return Err("Unsupported pattern escape".into()),
                }
            } else {
                Item::Range(c, c)
            };
            if self.peek() == Some('-') && self.s.get(self.i + 1).is_some_and(|c| *c != ']') {
                self.i += 1;
                let c = self.peek().ok_or("Unterminated pattern class")?;
                self.i += 1;
                let high = if c == '\\' {
                    match self.escape()? {
                        Escaped::Char(c) => c,
                        _ => return Err("Invalid pattern class range".into()),
                    }
                } else {
                    c
                };
                let Item::Range(low, _) = low else {
                    return Err("Invalid pattern class range".into());
                };
                if high < low {
                    return Err("Invalid pattern class range".into());
                }
                items.push(Item::Range(low, high));
            } else {
                items.push(low);
            }
        }
        Ok(Node::Class(negated, items))
    }
}

/// Whether `new URL(input)` succeeds without a base. Implements scheme parsing and
/// special-scheme authority rules (empty host, forbidden host code points, percent
/// decoding, IPv4 numbers, bracketed IPv6 shape, port range). Non-ASCII hosts are
/// admitted without IDNA mapping; non-special schemes are admitted after the scheme.
pub fn absolute_url(input: &str) -> bool {
    let s: String = input
        .trim_matches(|c: char| c <= ' ')
        .chars()
        .filter(|c| !matches!(c, '\t' | '\n' | '\r'))
        .collect();
    let Some(colon) = s.find(':') else {
        return false;
    };
    let scheme = &s[..colon];
    let mut chars = scheme.chars();
    if !chars.next().is_some_and(|c| c.is_ascii_alphabetic())
        || !chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
    {
        return false;
    }
    match scheme.to_ascii_lowercase().as_str() {
        "http" | "https" | "ws" | "wss" | "ftp" => special_authority(&s[colon + 1..]),
        _ => true,
    }
}
fn special_authority(rest: &str) -> bool {
    let rest = rest.trim_start_matches(['/', '\\']);
    let end = rest.find(['/', '\\', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..end];
    let host_port = match authority.rfind('@') {
        Some(i) => &authority[i + 1..],
        None => authority,
    };
    if let Some(bracketed) = host_port.strip_prefix('[') {
        let Some(close) = bracketed.find(']') else {
            return false;
        };
        let after = &bracketed[close + 1..];
        let port = match after.strip_prefix(':') {
            Some(p) => p,
            None if after.is_empty() => "",
            None => return false,
        };
        return ipv6(&bracketed[..close]) && port_ok(port);
    }
    let (host, port) = match host_port.find(':') {
        Some(i) => (&host_port[..i], &host_port[i + 1..]),
        None => (host_port, ""),
    };
    !host.is_empty() && port_ok(port) && domain(host)
}
fn port_ok(port: &str) -> bool {
    port.is_empty()
        || (port.bytes().all(|b| b.is_ascii_digit()) && port.parse::<u64>().is_ok_and(|p| p <= 65535))
}
fn ipv6(s: &str) -> bool {
    !s.is_empty()
        && s.contains(':')
        && s.chars().all(|c| c.is_ascii_hexdigit() || c == ':' || c == '.')
        && s.matches("::").count() <= 1
        && s.split(':').count() <= 8
        && s.split(':').all(|g| g.len() <= 4 || g.contains('.'))
}
fn percent_decode(s: &str) -> Option<String> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() && b[i + 1].is_ascii_hexdigit() && b[i + 2].is_ascii_hexdigit() {
            out.push(u8::from_str_radix(&s[i + 1..i + 3], 16).ok()?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}
fn domain(host: &str) -> bool {
    let Some(decoded) = percent_decode(host) else {
        return false;
    };
    if decoded
        .chars()
        .any(|c| c <= ' ' || c == '\u{7f}' || "#%/:<>?@[\\]^|".contains(c))
    {
        return false;
    }
    let lower = decoded.to_ascii_lowercase();
    let mut parts: Vec<&str> = lower.split('.').collect();
    if parts.len() > 1 && parts.last() == Some(&"") {
        parts.pop();
    }
    let last = parts.last().copied().unwrap_or("");
    let numeric = !last.is_empty()
        && (last.bytes().all(|b| b.is_ascii_digit())
            || last
                .strip_prefix("0x")
                .is_some_and(|h| h.bytes().all(|b| b.is_ascii_hexdigit())));
    !numeric || ipv4(&parts)
}
fn ipv4(parts: &[&str]) -> bool {
    if parts.len() > 4 {
        return false;
    }
    let mut numbers = Vec::with_capacity(parts.len());
    for part in parts {
        if part.is_empty() {
            return false;
        }
        let (digits, radix) = if let Some(h) = part.strip_prefix("0x") {
            (h, 16)
        } else if part.len() > 1 && part.starts_with('0') {
            (&part[1..], 8)
        } else {
            (*part, 10)
        };
        if !digits.chars().all(|c| c.is_digit(radix)) {
            return false;
        }
        let value = if digits.is_empty() {
            0
        } else {
            match u128::from_str_radix(digits, radix) {
                Ok(v) => v,
                Err(_) => return false,
            }
        };
        numbers.push(value);
    }
    let Some((last, init)) = numbers.split_last() else {
        return false;
    };
    init.iter().all(|n| *n <= 255) && *last < 256u128.pow(5 - numbers.len() as u32)
}
