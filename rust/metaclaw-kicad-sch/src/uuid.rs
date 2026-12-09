//! Uuids for new items. The caller supplies the source: the browser passes its own (for example from
//! `crypto.randomUUID`), tests a seeded one, so a replayed command sequence gives the same files.

/// Gives the uuid of each new item, in the lowercase 8-4-4-4-12 form KiCad writes.
pub trait UuidSource {
    fn next_uuid(&mut self) -> String;
}

/// Deterministic version-4 uuids from a seed (splitmix64), for tests and replays.
#[derive(Clone, Debug)]
pub struct SeededUuids {
    state: u64,
}

impl SeededUuids {
    pub fn new(seed: u64) -> SeededUuids {
        SeededUuids { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

impl UuidSource for SeededUuids {
    fn next_uuid(&mut self) -> String {
        let mut b = [0u8; 16];
        b[..8].copy_from_slice(&self.next_u64().to_le_bytes());
        b[8..].copy_from_slice(&self.next_u64().to_le_bytes());
        b[6] = (b[6] & 0x0f) | 0x40;
        b[8] = (b[8] & 0x3f) | 0x80;
        format_uuid(&b)
    }
}

/// Uuids handed over in advance (for a caller that generates them elsewhere). When the list runs out it
/// continues with seeded uuids from `fallback_seed`, so a command never fails for want of uuids.
#[derive(Clone, Debug)]
pub struct UuidList {
    list: std::collections::VecDeque<String>,
    fallback: SeededUuids,
    used_fallback: usize,
}

impl UuidList {
    pub fn new(uuids: impl IntoIterator<Item = String>, fallback_seed: u64) -> UuidList {
        UuidList {
            list: uuids.into_iter().collect(),
            fallback: SeededUuids::new(fallback_seed),
            used_fallback: 0,
        }
    }
    /// How many uuids came from the fallback because the list was used up.
    pub fn used_fallback(&self) -> usize {
        self.used_fallback
    }
    pub fn remaining(&self) -> usize {
        self.list.len()
    }
}

impl UuidSource for UuidList {
    fn next_uuid(&mut self) -> String {
        match self.list.pop_front() {
            Some(u) => u,
            None => {
                self.used_fallback += 1;
                self.fallback.next_uuid()
            }
        }
    }
}

/// 16 bytes as `xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`.
pub fn format_uuid(b: &[u8; 16]) -> String {
    let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

/// Whether `s` has the 8-4-4-4-12 hexadecimal form.
pub fn is_uuid(s: &str) -> bool {
    let parts: Vec<&str> = s.split('-').collect();
    parts.len() == 5
        && parts
            .iter()
            .zip([8, 4, 4, 4, 12])
            .all(|(p, n)| p.len() == n && p.bytes().all(|c| c.is_ascii_hexdigit()))
}

/// The 16 bytes KiCad's `KIID` holds for a uuid written as `text` (`KIID::KIID( const std::string& )`):
/// one to eight hex digits are a legacy timestamp in bytes 12..15 (two digits per byte counted from the
/// end, leading bytes zero); otherwise boost's string parser, which takes 32 hex digits, optionally with
/// dashes in the 8-4-4-4-12 places and optionally in braces. `None` where KiCad's parse fails: KiCad then
/// assigns a random uuid, so nothing that depends on it can be predicted.
pub fn kiid_bytes(text: &str) -> Option<[u8; 16]> {
    let mut b = [0u8; 16];
    if !text.is_empty() && text.len() <= 8 && text.bytes().all(|c| c.is_ascii_hexdigit()) {
        let n = text.len() as isize;
        for i in 0..4isize {
            let end = n - 8 + i * 2 + 2;
            let start = (n - 8 + i * 2).max(0);
            let len = (end - start).max(0);
            if len > 0 {
                let octet = &text[start as usize..(start + len) as usize];
                b[12 + i as usize] = u8::from_str_radix(octet, 16).ok()?;
            }
        }
        return Some(b);
    }
    let inner = match text.strip_prefix('{') {
        Some(t) => t.strip_suffix('}')?,
        None => text,
    };
    let hex: String = if inner.len() == 36 {
        if !is_uuid(inner) {
            return None;
        }
        inner.chars().filter(|&c| c != '-').collect()
    } else if inner.len() == 32 {
        inner.to_string()
    } else {
        return None;
    };
    if !hex.bytes().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    for (i, byte) in b.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(b)
}

/// `boost::uuids::hash_value` as boost 1.90 defines it (the boost of KiCad 10.0.8's Windows build), which
/// `KIID::Hash` returns: four little-endian 32-bit words folded with `hash_mix_mx`, then `hash_mix_fmx`.
/// KiCad's own format, not a check: it names the nets of unannotated symbols.
pub fn kiid_hash(b: &[u8; 16]) -> u64 {
    fn mx(x: u64) -> u64 {
        let x = x.wrapping_mul(0xD96A_AA55);
        x ^ (x >> 16)
    }
    let mut r: u64 = 0;
    for w in b.as_chunks::<4>().0 {
        let word = u32::from_le_bytes(*w) as u64;
        r = mx(r.wrapping_add(word));
    }
    let r = r.wrapping_mul(0x7DF9_54AB);
    r ^ (r >> 16)
}

/// The eight hex digits KiCad 10 writes in the net name of a pin of an unannotated symbol
/// (`%08x` of the low 32 bits of `KIID::Hash`), or `None` where KiCad would draw a random uuid.
pub fn kiid_short_hash(text: &str) -> Option<String> {
    kiid_bytes(text).map(|b| format!("{:08x}", kiid_hash(&b) & 0xFFFF_FFFF))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kiid_short_hash_is_kicads() {
        // Observed in kicad-cli 10.0.8 netlists (tests/fixtures/probes/unannotated).
        for (u, h) in [
            ("9efe60dd-0fd0-45d3-a081-1ca517b291a2", "b9200274"),
            ("9efe60dd-0fd0-45d3-a081-1ca517b291a3", "14085361"),
            ("00000000-0000-0000-0000-000000000001", "13a7d0aa"),
            ("3A236C46-0000-4000-8000-ABCDEF012345", "d7783113"),
            ("{12345678-90ab-4cde-8f01-234567890abc}", "3600527f"),
            ("123456789abc4def8123456789abcdef", "a98fa755"),
            ("1234ABCD", "ce890646"),
            ("abc", "e702ac10"),
        ] {
            assert_eq!(kiid_short_hash(u).as_deref(), Some(h), "{u}");
        }
        assert_eq!(kiid_short_hash("not a uuid"), None);
        assert_eq!(kiid_short_hash(""), None);
    }

    #[test]
    fn seeded_uuids_are_valid_distinct_and_repeatable() {
        let mut a = SeededUuids::new(7);
        let mut b = SeededUuids::new(7);
        let xs: Vec<String> = (0..1000).map(|_| a.next_uuid()).collect();
        let ys: Vec<String> = (0..1000).map(|_| b.next_uuid()).collect();
        assert_eq!(xs, ys);
        let set: std::collections::HashSet<&String> = xs.iter().collect();
        assert_eq!(set.len(), 1000);
        for x in &xs {
            assert!(is_uuid(x), "{x}");
            assert_eq!(&x[14..15], "4");
        }
    }
}
