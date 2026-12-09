//! Damaged and hostile archives return errors, never panic.

mod common;

use metaclaw_kicad_project::{
    Compression, Limits, ProjectError, Workspace, ZipOptions, ZipTime, list_zip,
};

fn time() -> ZipTime {
    ZipTime {
        year: 2026,
        month: 11,
        day: 14,
        hour: 22,
        minute: 0,
        second: 0,
    }
}

fn small_zip(compression: Compression) -> Vec<u8> {
    let ws = Workspace::from_entries(
        [
            ("a/one.txt", b"hello hello hello".to_vec()),
            ("b.txt", b"x".to_vec()),
        ],
        &Limits::default(),
    )
    .unwrap();
    ws.to_zip(&ZipOptions {
        compression,
        folders: false,
        ..ZipOptions::new(time())
    })
    .unwrap()
}

/// Offsets of the central directory entries.
fn central(z: &[u8]) -> Vec<usize> {
    (0..z.len().saturating_sub(4))
        .filter(|i| z[*i..*i + 4] == [0x50, 0x4b, 0x01, 0x02])
        .collect()
}

fn put16(z: &mut [u8], at: usize, v: u16) {
    z[at..at + 2].copy_from_slice(&v.to_le_bytes());
}

fn put32(z: &mut [u8], at: usize, v: u32) {
    z[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

fn eocd(z: &[u8]) -> usize {
    z.len() - 22
}

#[test]
fn crafted_archives_are_refused_with_their_reason() {
    let l = Limits::default();
    let z = small_zip(Compression::Deflate(6));
    assert!(Workspace::from_zip(&z, &l).is_ok());
    let c = central(&z);
    assert_eq!(c.len(), 2);

    let mut enc = z.clone();
    put16(&mut enc, c[0] + 8, 1);
    assert_eq!(
        Workspace::from_zip(&enc, &l),
        Err(ProjectError::Encrypted {
            path: "a/one.txt".into()
        })
    );
    let mut aes = z.clone();
    put16(&mut aes, c[0] + 10, 99);
    assert!(matches!(
        Workspace::from_zip(&aes, &l),
        Err(ProjectError::Encrypted { .. })
    ));
    let mut bzip = z.clone();
    put16(&mut bzip, c[1] + 10, 12);
    assert_eq!(
        Workspace::from_zip(&bzip, &l),
        Err(ProjectError::UnsupportedCompression {
            path: "b.txt".into(),
            method: 12
        })
    );
    let mut link = z.clone();
    put16(&mut link, c[0] + 4, 3 << 8 | 20);
    put32(&mut link, c[0] + 38, 0o120777 << 16);
    assert!(matches!(
        Workspace::from_zip(&link, &l),
        Err(ProjectError::SymbolicLink { .. })
    ));
    let mut z64 = z.clone();
    put32(&mut z64, c[0] + 24, 0xFFFF_FFFF);
    assert_eq!(Workspace::from_zip(&z64, &l), Err(ProjectError::Zip64));
    let mut z64e = z.clone();
    let e = eocd(&z64e);
    put16(&mut z64e, e + 10, 0xFFFF);
    put16(&mut z64e, e + 8, 0xFFFF);
    assert_eq!(Workspace::from_zip(&z64e, &l), Err(ProjectError::Zip64));
    let mut disk = z.clone();
    let e = eocd(&disk);
    put16(&mut disk, e + 4, 1);
    assert_eq!(Workspace::from_zip(&disk, &l), Err(ProjectError::MultiDisk));
    assert_eq!(
        Workspace::from_zip(b"not a zip at all, but long enough..", &l),
        Err(ProjectError::NotZip)
    );
    assert_eq!(Workspace::from_zip(b"", &l), Err(ProjectError::NotZip));

    // A declared size smaller than the data: the entry inflates beyond it.
    let mut short = z.clone();
    put32(&mut short, c[0] + 24, 5);
    assert!(
        matches!(
            Workspace::from_zip(&short, &l),
            Err(ProjectError::CorruptArchive { .. })
        ),
        "{:?}",
        Workspace::from_zip(&short, &l)
    );
    // A CRC that does not match the data.
    let mut crc = z.clone();
    crc[c[0] + 16] ^= 0xFF;
    assert!(matches!(
        Workspace::from_zip(&crc, &l),
        Err(ProjectError::CorruptArchive { .. })
    ));

    // Escaping and absolute names, written by our own writer with the name patched afterwards.
    let ws = Workspace::from_entries([("aa/x.txt", b"1".to_vec())], &l).unwrap();
    let base = ws
        .to_zip(&ZipOptions {
            folders: false,
            ..ZipOptions::new(time())
        })
        .unwrap();
    for bad in ["../x.txt", "/a/x.txt", "C:/x.txt", "..\\aaa\\x"] {
        assert_eq!(bad.len(), "aa/x.txt".len());
        let patched: Vec<u8> = {
            let mut p = base.clone();
            for start in (0..p.len() - 8)
                .filter(|i| &p[*i..*i + 8] == b"aa/x.txt")
                .collect::<Vec<_>>()
            {
                p[start..start + 8].copy_from_slice(bad.as_bytes());
            }
            p
        };
        let err = Workspace::from_zip(&patched, &l).unwrap_err();
        assert!(matches!(err, ProjectError::Path { .. }), "{bad}: {err:?}");
    }

    // Limits are checked from the declared sizes, before anything is inflated.
    let zeros = Workspace::from_entries([("zeros.bin", vec![0u8; 50 << 20])], &l).unwrap();
    let bomb = zeros
        .to_zip(&ZipOptions {
            folders: false,
            ..ZipOptions::new(time())
        })
        .unwrap();
    println!("50 MiB of zeros deflate to {} bytes", bomb.len());
    let tight = Limits {
        max_file_bytes: 1 << 20,
        ..Limits::default()
    };
    assert!(matches!(
        Workspace::from_zip(&bomb, &tight),
        Err(ProjectError::FileTooLarge { .. })
    ));
    let total = Limits {
        max_total_bytes: 10,
        ..Limits::default()
    };
    assert!(matches!(
        Workspace::from_zip(&z, &total),
        Err(ProjectError::TotalTooLarge { .. })
    ));
    let few = Limits {
        max_files: 1,
        ..Limits::default()
    };
    assert!(matches!(
        Workspace::from_zip(&z, &few),
        Err(ProjectError::TooManyFiles { .. })
    ));
    let archive = Limits {
        max_archive_bytes: 10,
        ..Limits::default()
    };
    assert!(matches!(
        Workspace::from_zip(&z, &archive),
        Err(ProjectError::ArchiveTooLarge { .. })
    ));

    // Two entries that differ only in case.
    let two = Workspace::from_entries(
        [("aa/x.txt", b"1".to_vec()), ("aa/y.txt", b"2".to_vec())],
        &l,
    )
    .unwrap();
    let mut two_zip = two
        .to_zip(&ZipOptions {
            folders: false,
            ..ZipOptions::new(time())
        })
        .unwrap();
    for start in (0..two_zip.len() - 8)
        .filter(|i| &two_zip[*i..*i + 8] == b"aa/y.txt")
        .collect::<Vec<_>>()
    {
        two_zip[start..start + 8].copy_from_slice(b"AA/X.txt");
    }
    assert!(matches!(
        Workspace::from_zip(&two_zip, &l),
        Err(ProjectError::Duplicate { .. })
    ));
}

/// A deterministic generator for the damage below.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
}

#[test]
fn damaged_archives_never_panic() {
    let l = Limits::default();
    let mut zips = vec![
        small_zip(Compression::Deflate(6)),
        small_zip(Compression::Stored),
    ];
    zips.push(common::mini().to_zip(&ZipOptions::new(time())).unwrap());
    let (mut refused, mut accepted, mut cases) = (0usize, 0usize, 0usize);
    for z in &zips {
        // Every truncation.
        for n in 0..z.len() {
            cases += 1;
            match Workspace::from_zip(&z[..n], &l) {
                Ok(_) => accepted += 1,
                Err(_) => refused += 1,
            }
        }
        // Random byte changes, deletions and insertions.
        let mut rng = Lcg(z.len() as u64);
        for _ in 0..3000 {
            let mut d = z.clone();
            for _ in 0..1 + rng.next() % 4 {
                let at = (rng.next() as usize) % d.len();
                match rng.next() % 3 {
                    0 => d[at] = rng.next() as u8,
                    1 => {
                        d.remove(at);
                    }
                    _ => d.insert(at, rng.next() as u8),
                }
            }
            cases += 1;
            match Workspace::from_zip(&d, &l) {
                Ok(_) => accepted += 1,
                Err(_) => refused += 1,
            }
            let _ = list_zip(&d, &l);
        }
    }
    println!(
        "{cases} damaged archives: {refused} refused, {accepted} accepted (damage outside what the format checks)"
    );
    assert_eq!(refused + accepted, cases);
    assert!(refused > cases / 2);
}
