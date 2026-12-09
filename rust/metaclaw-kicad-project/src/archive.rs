//! Zip import and export.
//!
//! The central directory is read here first, so that every refusal comes with a clear reason before anything is
//! inflated: zip64 records, split archives, encryption (traditional and AES), symbolic links, compression other
//! than stored and deflate, declared sizes over the limits, and names that leave the archive's root. The `zip`
//! crate then inflates the accepted entries and checks their CRC. Names are UTF-8 when the archive says so
//! (general purpose flag bit 11 or an Info-ZIP Unicode path field), otherwise code page 437 as the format defines.

use std::io::{Cursor, Read, Write};

use crate::error::ProjectError;
use crate::path;
use crate::workspace::{Limits, Workspace};

const EOCD: u32 = 0x0605_4b50;
const ZIP64_LOCATOR: u32 = 0x0706_4b50;
const CENTRAL: u32 = 0x0201_4b50;

/// One entry of the central directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchiveEntry {
    pub name: String,
    pub is_folder: bool,
    /// 0 stored, 8 deflate.
    pub method: u16,
    pub compressed_size: u64,
    pub size: u64,
    /// The CRC-32 the central directory declares for the data.
    pub crc32: u32,
    /// Offset of the entry's local header.
    pub header_offset: u64,
    /// The name's bytes as stored (before decoding), to check that the inflating reader reads the same entry.
    raw_name: Vec<u8>,
}

fn u16_at(b: &[u8], i: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(i..i + 2)?.try_into().ok()?))
}

fn u32_at(b: &[u8], i: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(i..i + 4)?.try_into().ok()?))
}

/// The end-of-central-directory record: (offset of the record, entries, central directory size and offset).
fn find_eocd(b: &[u8]) -> Result<(usize, u16, u32, u32), ProjectError> {
    if b.len() < 22 {
        return Err(ProjectError::NotZip);
    }
    let lowest = b.len().saturating_sub(22 + 0xFFFF);
    let mut i = b.len() - 22;
    loop {
        if u32_at(b, i) == Some(EOCD) {
            let comment = u16_at(b, i + 20).unwrap_or(0) as usize;
            if i + 22 + comment == b.len() {
                let disk = u16_at(b, i + 4).unwrap_or(0);
                let cd_disk = u16_at(b, i + 6).unwrap_or(0);
                let on_disk = u16_at(b, i + 8).unwrap_or(0);
                let total = u16_at(b, i + 10).unwrap_or(0);
                let size = u32_at(b, i + 12).unwrap_or(0);
                let offset = u32_at(b, i + 16).unwrap_or(0);
                if i >= 20 && u32_at(b, i - 20) == Some(ZIP64_LOCATOR) {
                    return Err(ProjectError::Zip64);
                }
                if total == 0xFFFF || size == 0xFFFF_FFFF || offset == 0xFFFF_FFFF {
                    return Err(ProjectError::Zip64);
                }
                if disk != 0 || cd_disk != 0 || on_disk != total {
                    return Err(ProjectError::MultiDisk);
                }
                return Ok((i, total, size, offset));
            }
        }
        if i == lowest {
            return Err(ProjectError::NotZip);
        }
        i -= 1;
    }
}

/// Code page 437, the zip format's default name encoding, for bytes 0x80-0xFF.
const CP437_HIGH: [char; 128] = [
    'Ç', 'ü', 'é', 'â', 'ä', 'à', 'å', 'ç', 'ê', 'ë', 'è', 'ï', 'î', 'ì', 'Ä', 'Å', 'É', 'æ', 'Æ',
    'ô', 'ö', 'ò', 'û', 'ù', 'ÿ', 'Ö', 'Ü', '¢', '£', '¥', '₧', 'ƒ', 'á', 'í', 'ó', 'ú', 'ñ', 'Ñ',
    'ª', 'º', '¿', '⌐', '¬', '½', '¼', '¡', '«', '»', '░', '▒', '▓', '│', '┤', '╡', '╢', '╖', '╕',
    '╣', '║', '╗', '╝', '╜', '╛', '┐', '└', '┴', '┬', '├', '─', '┼', '╞', '╟', '╚', '╔', '╩', '╦',
    '╠', '═', '╬', '╧', '╨', '╤', '╥', '╙', '╘', '╒', '╓', '╫', '╪', '┘', '┌', '█', '▄', '▌', '▐',
    '▀', 'α', 'ß', 'Γ', 'π', 'Σ', 'σ', 'µ', 'τ', 'Φ', 'Θ', 'Ω', 'δ', '∞', 'φ', 'ε', '∩', '≡', '±',
    '≥', '≤', '⌠', '⌡', '÷', '≈', '°', '∙', '·', '√', 'ⁿ', '²', '■', '\u{a0}',
];

fn cp437(b: &[u8]) -> String {
    b.iter()
        .map(|c| {
            if *c < 0x80 {
                *c as char
            } else {
                CP437_HIGH[(*c - 0x80) as usize]
            }
        })
        .collect()
}

/// The Info-ZIP Unicode path extra field (0x7075), when present and of version 1.
/// The field applies only while its CRC-32 matches the stored name (APPNOTE 4.6.9): a tool that renamed the
/// entry without updating the field leaves a stale Unicode name, which is ignored.
fn unicode_path<'a>(extra: &'a [u8], raw_name: &[u8]) -> Option<&'a [u8]> {
    let mut i = 0;
    while i + 4 <= extra.len() {
        let id = u16_at(extra, i)?;
        let len = u16_at(extra, i + 2)? as usize;
        let data = extra.get(i + 4..i + 4 + len)?;
        if id == 0x7075
            && data.len() > 5
            && data[0] == 1
            && u32_at(data, 1) == Some(crc32(raw_name))
        {
            return Some(&data[5..]);
        }
        i += 4 + len;
    }
    None
}

/// CRC-32 (IEEE, reflected), as the zip format defines it for names and data.
fn crc32(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for b in data {
        c ^= u32::from(*b);
        for _ in 0..8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ 0xEDB8_8320
            } else {
                c >> 1
            };
        }
    }
    !c
}

fn has_extra(extra: &[u8], wanted: u16) -> bool {
    let mut i = 0;
    while i + 4 <= extra.len() {
        let (Some(id), Some(len)) = (u16_at(extra, i), u16_at(extra, i + 2)) else {
            return false;
        };
        if id == wanted {
            return true;
        }
        i += 4 + len as usize;
    }
    false
}

/// Read and check the central directory (no data is inflated).
pub fn list_zip(bytes: &[u8], limits: &Limits) -> Result<Vec<ArchiveEntry>, ProjectError> {
    if bytes.len() as u64 > limits.max_archive_bytes {
        return Err(ProjectError::ArchiveTooLarge {
            bytes: bytes.len() as u64,
            limit: limits.max_archive_bytes,
        });
    }
    let (eocd, count, size, offset) = find_eocd(bytes)?;
    // u64 arithmetic: on wasm32 `usize` is 32 bits and offset + size may overflow it.
    let end64 = u64::from(offset) + u64::from(size);
    if end64 > eocd as u64 {
        return Err(ProjectError::corrupt(
            "the central directory lies outside the archive",
        ));
    }
    let (start, end) = (offset as usize, end64 as usize);
    if end > eocd {
        return Err(ProjectError::corrupt(
            "the central directory lies outside the archive",
        ));
    }
    let cd = &bytes[start..end];
    let mut entries = Vec::with_capacity(count as usize);
    let mut files = 0usize;
    let mut total = 0u64;
    let mut i = 0usize;
    for n in 0..count {
        let bad = || {
            ProjectError::corrupt(format!(
                "central directory entry {n} is truncated or malformed"
            ))
        };
        if u32_at(cd, i) != Some(CENTRAL) {
            return Err(bad());
        }
        let made_by = u16_at(cd, i + 4).ok_or_else(bad)?;
        let flags = u16_at(cd, i + 8).ok_or_else(bad)?;
        let method = u16_at(cd, i + 10).ok_or_else(bad)?;
        let crc = u32_at(cd, i + 16).ok_or_else(bad)?;
        let csize = u32_at(cd, i + 20).ok_or_else(bad)?;
        let usize_ = u32_at(cd, i + 24).ok_or_else(bad)?;
        let name_len = u16_at(cd, i + 28).ok_or_else(bad)? as usize;
        let extra_len = u16_at(cd, i + 30).ok_or_else(bad)? as usize;
        let comment_len = u16_at(cd, i + 32).ok_or_else(bad)? as usize;
        let external = u32_at(cd, i + 38).ok_or_else(bad)?;
        let local = u32_at(cd, i + 42).ok_or_else(bad)?;
        let raw_name = cd.get(i + 46..i + 46 + name_len).ok_or_else(bad)?;
        let extra = cd
            .get(i + 46 + name_len..i + 46 + name_len + extra_len)
            .ok_or_else(bad)?;
        i += 46 + name_len + extra_len + comment_len;
        if i > cd.len() {
            return Err(bad());
        }
        let name = if flags & 0x0800 != 0 {
            String::from_utf8(raw_name.to_vec()).map_err(|_| {
                ProjectError::corrupt(format!("entry {n}: the name is marked UTF-8 but is not"))
            })?
        } else if let Some(u) = unicode_path(extra, raw_name) {
            String::from_utf8(u.to_vec()).map_err(|_| {
                ProjectError::corrupt(format!("entry {n}: the Unicode path field is not UTF-8"))
            })?
        } else {
            cp437(raw_name)
        };
        if csize == 0xFFFF_FFFF
            || usize_ == 0xFFFF_FFFF
            || local == 0xFFFF_FFFF
            || has_extra(extra, 0x0001)
        {
            return Err(ProjectError::Zip64);
        }
        if flags & 0x0041 != 0 || method == 99 {
            return Err(ProjectError::Encrypted { path: name });
        }
        if made_by >> 8 == 3 && (external >> 16) & 0o170000 == 0o120000 {
            return Err(ProjectError::SymbolicLink { path: name });
        }
        // The local header may carry zip64 sizes that the central directory leaves out (Python's
        // `force_zip64` does this), and must be where the central directory says.
        let local = local as usize;
        if local >= start || u32_at(bytes, local) != Some(0x0403_4b50) {
            return Err(ProjectError::corrupt(format!(
                "{name}: no local header at offset {local}"
            )));
        }
        let local_name = u16_at(bytes, local + 26).ok_or_else(bad)? as usize;
        let local_extra = u16_at(bytes, local + 28).ok_or_else(bad)? as usize;
        let extra_at = local + 30 + local_name;
        let local_extra = bytes
            .get(extra_at..extra_at + local_extra)
            .filter(|_| extra_at + local_extra <= start)
            .ok_or_else(|| {
                ProjectError::corrupt(format!("{name}: the local header is truncated"))
            })?;
        if has_extra(local_extra, 0x0001) {
            return Err(ProjectError::Zip64);
        }
        let is_folder = name.ends_with('/') || name.ends_with('\\');
        if is_folder {
            // A folder entry still may not leave the root.
            if let Err(e) = path::normalize(name.trim_end_matches(['/', '\\']))
                && !matches!(e, path::PathError::Empty)
            {
                return Err(ProjectError::path(&name, e));
            }
        } else {
            if method != 0 && method != 8 {
                return Err(ProjectError::UnsupportedCompression { path: name, method });
            }
            path::normalize(&name).map_err(|e| ProjectError::path(&name, e))?;
            files += 1;
            if files > limits.max_files {
                return Err(ProjectError::TooManyFiles {
                    limit: limits.max_files,
                });
            }
            if u64::from(usize_) > limits.max_file_bytes {
                return Err(ProjectError::FileTooLarge {
                    path: name,
                    bytes: u64::from(usize_),
                    limit: limits.max_file_bytes,
                });
            }
            total += u64::from(usize_);
            if total > limits.max_total_bytes {
                return Err(ProjectError::TotalTooLarge {
                    bytes: total,
                    limit: limits.max_total_bytes,
                });
            }
        }
        entries.push(ArchiveEntry {
            name,
            is_folder,
            method,
            compressed_size: u64::from(csize),
            size: u64::from(usize_),
            crc32: crc,
            header_offset: local as u64,
            raw_name: raw_name.to_vec(),
        });
    }
    if i != cd.len() {
        return Err(ProjectError::corrupt(
            "the central directory has more bytes than its entries",
        ));
    }
    Ok(entries)
}

/// The files of a zip archive as a workspace (folder entries give no files).
pub fn read_zip(bytes: &[u8], limits: &Limits) -> Result<Workspace, ProjectError> {
    let entries = list_zip(bytes, limits)?;
    let mut archive = zip::ZipArchive::new(Cursor::new(bytes))
        .map_err(|e| ProjectError::corrupt(e.to_string()))?;
    if archive.len() != entries.len() {
        return Err(ProjectError::corrupt(
            "the entry count differs between readers",
        ));
    }
    let mut ws = Workspace::new();
    for (i, entry) in entries.iter().enumerate() {
        if entry.is_folder {
            continue;
        }
        let mut file = archive
            .by_index(i)
            .map_err(|e| ProjectError::corrupt(format!("{}: {e}", entry.name)))?;
        // Both readers must describe the same entry; a crafted archive (two end records, overlapping entries)
        // could otherwise put one entry's data under another's checked name.
        if file.name_raw() != entry.raw_name.as_slice()
            || file.size() != entry.size
            || file.compressed_size() != entry.compressed_size
            || file.crc32() != entry.crc32
            || file.header_start() != entry.header_offset
        {
            return Err(ProjectError::corrupt(format!(
                "{}: the entry reads differently in the inflating reader",
                entry.name
            )));
        }
        let mut data = Vec::with_capacity(entry.size as usize);
        // One byte more than declared shows an entry that inflates beyond its size.
        (&mut file)
            .take(entry.size + 1)
            .read_to_end(&mut data)
            .map_err(|e| ProjectError::corrupt(format!("{}: {e}", entry.name)))?;
        if data.len() as u64 != entry.size {
            return Err(ProjectError::corrupt(format!(
                "{}: {} bytes inflated, {} declared",
                entry.name,
                data.len(),
                entry.size
            )));
        }
        ws.insert(&entry.name, data, limits)?;
    }
    Ok(ws)
}

/// The modification time written for every entry (zip stores local time with two-second resolution, years
/// 1980-2107; an odd second is rounded down by the format).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZipTime {
    pub year: u16,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compression {
    Stored,
    /// Deflate at a level of 1 (fastest) to 9 (smallest).
    Deflate(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZipOptions {
    pub time: ZipTime,
    pub compression: Compression,
    /// Write an entry for every folder (before the files in it). Readers that rebuild folders from file paths
    /// do not need them; some unzip tools show empty folders only through them.
    pub folders: bool,
}

impl ZipOptions {
    /// Deflate level 6 with folder entries.
    pub fn new(time: ZipTime) -> Self {
        ZipOptions {
            time,
            compression: Compression::Deflate(6),
            folders: true,
        }
    }
}

/// Write files as a zip archive in the order given (callers pass path order for a deterministic archive). Paths
/// must be normalized workspace paths. The same files and options always give the same bytes.
pub fn write_zip<'a>(
    files: impl IntoIterator<Item = (&'a str, &'a [u8])>,
    options: &ZipOptions,
) -> Result<Vec<u8>, ProjectError> {
    let t = options.time;
    let time = zip::DateTime::from_date_and_time(t.year, t.month, t.day, t.hour, t.minute, t.second)
        .map_err(|_| ProjectError::Export {
            reason: format!(
                "{:04}-{:02}-{:02} {:02}:{:02}:{:02} cannot be stored in a zip archive (years 1980-2107)",
                t.year, t.month, t.day, t.hour, t.minute, t.second
            ),
        })?;
    let base = zip::write::SimpleFileOptions::default().last_modified_time(time);
    let file_options = match options.compression {
        Compression::Stored => base.compression_method(zip::CompressionMethod::Stored),
        Compression::Deflate(level) if (1..=9).contains(&level) => base
            .compression_method(zip::CompressionMethod::Deflated)
            .compression_level(Some(i64::from(level))),
        Compression::Deflate(level) => {
            return Err(ProjectError::Export {
                reason: format!("deflate level {level} is outside 1-9"),
            });
        }
    }
    .unix_permissions(0o644);
    let folder_options = base
        .compression_method(zip::CompressionMethod::Stored)
        .unix_permissions(0o755);
    let fail = |e: zip::result::ZipError| ProjectError::Export {
        reason: format!("zip writer: {e}"),
    };
    let mut w = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let mut written_folders: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    // Case-folded file paths and folders, so that the archive extracts on a case-insensitive file system and
    // reads back here (the same rules as [`Workspace::insert`]).
    let mut folded_files: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut folded_folders: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut count = 0usize;
    for (p, data) in files {
        let normal = path::normalize(p).map_err(|e| ProjectError::path(p, e))?;
        if normal != p {
            return Err(ProjectError::Export {
                reason: format!("{p:?} is not a normalized path"),
            });
        }
        let key = path::fold(p);
        if folded_files.contains(&key) || folded_folders.contains(&key) {
            return Err(ProjectError::Export {
                reason: format!(
                    "{p:?} collides with another entry (same name, also by case, or a folder of another file)"
                ),
            });
        }
        let mut folder = path::parent(&key);
        while !folder.is_empty() {
            if folded_files.contains(folder) {
                return Err(ProjectError::Export {
                    reason: format!("{p:?} lies inside a path that is also a file"),
                });
            }
            folded_folders.insert(folder.to_string());
            folder = path::parent(folder);
        }
        folded_files.insert(key);
        if data.len() as u64 >= 0xFFFF_FFFF {
            return Err(ProjectError::Export {
                reason: format!("{p:?} needs zip64, which this writer does not produce"),
            });
        }
        if options.folders {
            let mut folder = String::new();
            for seg in p.split('/').take(p.split('/').count() - 1) {
                folder = path::child(&folder, seg);
                if written_folders.insert(folder.clone()) {
                    w.add_directory(folder.as_str(), folder_options)
                        .map_err(fail)?;
                    count += 1;
                }
            }
        }
        w.start_file(p, file_options).map_err(fail)?;
        w.write_all(data).map_err(|e| ProjectError::Export {
            reason: format!("zip writer: {e}"),
        })?;
        count += 1;
        if count >= 0xFFFF {
            return Err(ProjectError::Export {
                reason: "more than 65,534 entries need zip64, which this writer does not produce"
                    .to_string(),
            });
        }
    }
    let out = w.finish().map_err(fail)?.into_inner();
    if out.len() as u64 >= 0xFFFF_FFFF {
        return Err(ProjectError::Export {
            reason: "the archive would need zip64, which this writer does not produce".to_string(),
        });
    }
    Ok(out)
}

impl Workspace {
    /// Import a zip archive (see the module documentation for what is refused).
    pub fn from_zip(bytes: &[u8], limits: &Limits) -> Result<Workspace, ProjectError> {
        read_zip(bytes, limits)
    }

    /// The whole workspace as a zip archive, files in path order.
    pub fn to_zip(&self, options: &ZipOptions) -> Result<Vec<u8>, ProjectError> {
        write_zip(self.files(), options)
    }

    /// The named files as a zip archive, in path order.
    pub fn zip_files<'a>(
        &self,
        paths: impl IntoIterator<Item = &'a str>,
        options: &ZipOptions,
    ) -> Result<Vec<u8>, ProjectError> {
        let mut list: Vec<&str> = paths.into_iter().collect();
        list.sort_unstable();
        list.dedup();
        let mut files = Vec::with_capacity(list.len());
        for p in list {
            let bytes = self.get(p).ok_or_else(|| ProjectError::UnknownFile {
                path: p.to_string(),
            })?;
            files.push((p, bytes));
        }
        write_zip(files, options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn time() -> ZipTime {
        ZipTime {
            year: 2026,
            month: 11,
            day: 14,
            hour: 12,
            minute: 0,
            second: 0,
        }
    }

    #[test]
    fn round_trip_and_determinism() {
        let ws = Workspace::from_entries(
            [
                ("a/b.txt", b"hello".to_vec()),
                ("a/c/é.kicad_sch", vec![0u8; 1000]),
                ("z", vec![]),
            ],
            &Limits::default(),
        )
        .unwrap();
        let z1 = ws.to_zip(&ZipOptions::new(time())).unwrap();
        let z2 = ws.to_zip(&ZipOptions::new(time())).unwrap();
        assert_eq!(z1, z2);
        let names: Vec<String> = list_zip(&z1, &Limits::default())
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert_eq!(names, ["a/", "a/b.txt", "a/c/", "a/c/é.kicad_sch", "z"]);
        let back = Workspace::from_zip(&z1, &Limits::default()).unwrap();
        assert_eq!(back.to_entries(), ws.to_entries());
        let stored = ZipOptions {
            compression: Compression::Stored,
            folders: false,
            ..ZipOptions::new(time())
        };
        let z3 = ws.to_zip(&stored).unwrap();
        assert_eq!(
            Workspace::from_zip(&z3, &Limits::default())
                .unwrap()
                .to_entries(),
            ws.to_entries()
        );
        let bad_time = ZipOptions::new(ZipTime {
            year: 1970,
            ..time()
        });
        assert!(matches!(
            ws.to_zip(&bad_time),
            Err(ProjectError::Export { .. })
        ));
    }

    #[test]
    fn cp437_names() {
        assert_eq!(cp437(b"a\x82b"), "aéb");
        assert_eq!(cp437(&[0xFF]), "\u{a0}");
    }
}
