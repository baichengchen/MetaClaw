//! Net class pattern matching as KiCad does it: a pattern matches a net name when the whole name matches it
//! as a wildcard (`*` any run, `?` one character) or as a regular expression (anchored at both ends).
//! The regular expressions are a backtracking subset: literals, `.`, `[...]` / `[^...]` with ranges, `\d \w
//! \s \D \W \S` and escaped literals, groups `( )`, alternation `|`, `^ $` and the quantifiers `* + ? {m}
//! {m,} {m,n}`. A pattern that is not valid in this subset matches as a wildcard only.

#[derive(Clone, Debug, PartialEq)]
enum Atom {
    Char(char),
    Any,
    Class(bool, Vec<(char, char)>),
    Start,
    End,
    Group(Vec<Vec<Term>>),
}

#[derive(Clone, Debug, PartialEq)]
struct Term {
    atom: Atom,
    min: usize,
    max: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Matcher {
    wildcard: Vec<Vec<Term>>,
    regex: Option<Vec<Vec<Term>>>,
}

impl Matcher {
    pub(crate) fn new(pattern: &str) -> Matcher {
        let wildcard = vec![
            pattern
                .chars()
                .map(|c| match c {
                    '*' => Term {
                        atom: Atom::Any,
                        min: 0,
                        max: usize::MAX,
                    },
                    '?' => Term {
                        atom: Atom::Any,
                        min: 1,
                        max: 1,
                    },
                    c => Term {
                        atom: Atom::Char(c),
                        min: 1,
                        max: 1,
                    },
                })
                .collect(),
        ];
        let chars: Vec<char> = pattern.chars().collect();
        let mut p = Parser { s: &chars, i: 0 };
        let regex = p.alts().filter(|_| p.i == chars.len());
        Matcher { wildcard, regex }
    }

    pub(crate) fn matches(&self, text: &str) -> bool {
        let s: Vec<char> = text.chars().collect();
        full(&self.wildcard, &s) || self.regex.as_ref().is_some_and(|r| full(r, &s))
    }
}

fn full(alts: &[Vec<Term>], s: &[char]) -> bool {
    alts.iter()
        .any(|seq| seq_match(seq, s, 0, &mut |p| p == s.len()))
}

fn seq_match(seq: &[Term], s: &[char], pos: usize, k: &mut dyn FnMut(usize) -> bool) -> bool {
    match seq.split_first() {
        None => k(pos),
        Some((t, rest)) => rep(t, 0, s, pos, &mut |p| seq_match(rest, s, p, k)),
    }
}

fn rep(t: &Term, count: usize, s: &[char], pos: usize, k: &mut dyn FnMut(usize) -> bool) -> bool {
    if count < t.max
        && atom_match(&t.atom, s, pos, &mut |p| {
            (p != pos || count < t.min) && rep(t, count + 1, s, p, k)
        })
    {
        return true;
    }
    count >= t.min && k(pos)
}

fn atom_match(a: &Atom, s: &[char], pos: usize, k: &mut dyn FnMut(usize) -> bool) -> bool {
    match a {
        Atom::Char(c) => s.get(pos) == Some(c) && k(pos + 1),
        Atom::Any => pos < s.len() && k(pos + 1),
        Atom::Class(neg, ranges) => match s.get(pos) {
            Some(&c) => ranges.iter().any(|&(lo, hi)| c >= lo && c <= hi) != *neg && k(pos + 1),
            None => false,
        },
        Atom::Start => pos == 0 && k(pos),
        Atom::End => pos == s.len() && k(pos),
        Atom::Group(alts) => alts.iter().any(|seq| seq_match(seq, s, pos, k)),
    }
}

struct Parser<'a> {
    s: &'a [char],
    i: usize,
}

fn class_of(c: char) -> Option<(bool, Vec<(char, char)>)> {
    let digits = vec![('0', '9')];
    let word = vec![('a', 'z'), ('A', 'Z'), ('0', '9'), ('_', '_')];
    let space = vec![(' ', ' '), ('\t', '\r')];
    Some(match c {
        'd' => (false, digits),
        'D' => (true, digits),
        'w' => (false, word),
        'W' => (true, word),
        's' => (false, space),
        'S' => (true, space),
        _ => return None,
    })
}

impl Parser<'_> {
    fn peek(&self) -> Option<char> {
        self.s.get(self.i).copied()
    }

    fn alts(&mut self) -> Option<Vec<Vec<Term>>> {
        let mut alts = vec![self.seq()?];
        while self.peek() == Some('|') {
            self.i += 1;
            alts.push(self.seq()?);
        }
        Some(alts)
    }

    fn seq(&mut self) -> Option<Vec<Term>> {
        let mut seq = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            let atom = self.atom()?;
            let (min, max) = self.quantifier()?;
            if matches!(atom, Atom::Start | Atom::End) && (min, max) != (1, 1) {
                return None;
            }
            seq.push(Term { atom, min, max });
        }
        Some(seq)
    }

    fn atom(&mut self) -> Option<Atom> {
        let c = self.peek()?;
        self.i += 1;
        Some(match c {
            '.' => Atom::Any,
            '^' => Atom::Start,
            '$' => Atom::End,
            '(' => {
                if self.peek() == Some('?') {
                    return None;
                }
                let alts = self.alts()?;
                if self.peek() != Some(')') {
                    return None;
                }
                self.i += 1;
                Atom::Group(alts)
            }
            '[' => self.class()?,
            '\\' => {
                let e = self.peek()?;
                self.i += 1;
                match class_of(e) {
                    Some((neg, r)) => Atom::Class(neg, r),
                    None if e.is_ascii_alphanumeric() => return None,
                    None => Atom::Char(e),
                }
            }
            '*' | '+' | '?' | '{' | ')' | ']' => return None,
            c => Atom::Char(c),
        })
    }

    fn class(&mut self) -> Option<Atom> {
        let mut neg = false;
        if self.peek() == Some('^') {
            neg = true;
            self.i += 1;
        }
        let mut ranges = Vec::new();
        let mut first = true;
        loop {
            let c = self.peek()?;
            self.i += 1;
            if c == ']' && !first {
                break;
            }
            first = false;
            let lo = if c == '\\' {
                let e = self.peek()?;
                self.i += 1;
                if let Some((false, r)) = class_of(e) {
                    ranges.extend(r);
                    continue;
                }
                e
            } else {
                c
            };
            if self.peek() == Some('-') && self.s.get(self.i + 1).is_some_and(|&n| n != ']') {
                self.i += 1;
                let hi = self.peek()?;
                self.i += 1;
                if hi < lo {
                    return None;
                }
                ranges.push((lo, hi));
            } else {
                ranges.push((lo, lo));
            }
        }
        Some(Atom::Class(neg, ranges))
    }

    fn number(&mut self) -> Option<usize> {
        let start = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
        }
        self.s[start..self.i]
            .iter()
            .collect::<String>()
            .parse()
            .ok()
    }

    fn quantifier(&mut self) -> Option<(usize, usize)> {
        let q = match self.peek() {
            Some('*') => (0, usize::MAX),
            Some('+') => (1, usize::MAX),
            Some('?') => (0, 1),
            Some('{') => {
                self.i += 1;
                let min = self.number()?;
                let max = if self.peek() == Some(',') {
                    self.i += 1;
                    if self.peek() == Some('}') {
                        usize::MAX
                    } else {
                        self.number()?
                    }
                } else {
                    min
                };
                if self.peek() != Some('}') || max < min {
                    return None;
                }
                self.i += 1;
                return Some((min, max));
            }
            _ => return Some((1, 1)),
        };
        self.i += 1;
        if matches!(self.peek(), Some('*' | '+' | '?')) {
            // Lazy or possessive suffixes do not change whether a full match exists.
            self.i += 1;
        }
        Some(q)
    }
}

#[cfg(test)]
mod tests {
    use super::Matcher;

    #[test]
    fn wildcard_and_regex() {
        let m = |p: &str, t: &str| Matcher::new(p).matches(t);
        assert!(m("*/RF_CHIP", "/E1/RF_CHIP"));
        assert!(!m("*/RF_CHIP", "/E1/RF_CHIPX"));
        assert!(m("CLK_?", "CLK_A"));
        // As a regular expression "CLK_?" also matches "CLK_" and "CLK".
        assert!(m("CLK_?", "CLK_"));
        assert!(!m("CLK_?", "CLK_AB"));
        assert!(m("INJ?", "INJ"));
        assert!(m("INJ?", "INJ7"));
        assert!(m("/Injection/W*", "/Injection/W12"));
        assert!(m("D[0-9]+", "D17"));
        assert!(!m("D[0-9]+", "D"));
        assert!(m("(USB|ETH)_D[PN]", "ETH_DN"));
        assert!(m("^A.{2,3}$", "Abcd"));
        assert!(!m("^A.{2,3}$", "Abcde"));
        assert!(m("a\\.b", "a.b"));
        assert!(!m("a\\.b", "axb"));
        assert!(m("[^x]y", "zy"));
        assert!(m("3V8", "3V8"));
        assert!(!m("3V8", "3V8_IN"));
        assert!(!m("x(", "x"));
    }
}
