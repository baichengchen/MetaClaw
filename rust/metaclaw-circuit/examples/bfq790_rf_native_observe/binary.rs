use super::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{BufRead, BufReader, Read},
};
#[derive(Clone)]
pub struct Row {
    pub index: usize,
    pub values: [f64; 52],
}
pub struct Reader {
    file: BufReader<File>,
    pub columns: Vec<(String, String)>,
    pub points: usize,
    pub read: usize,
    pub bytes: u64,
}
impl Reader {
    pub fn open(p: &Path, cap: u64) -> Result<Self> {
        Self::open_count(p, cap, 3, 5_000_000)
    }
    /// Failed-run diagnostic ONLY: two retained accepted rows are never a trace admission.
    pub fn open_startup_pair(p: &Path, cap: u64) -> Result<Self> {
        Self::open_count(p, cap, 2, 2)
    }
    fn open_count(p: &Path, cap: u64, minimum: usize, maximum: usize) -> Result<Self> {
        let meta = fs::symlink_metadata(p).map_err(io)?;
        need(
            meta.is_file() && !meta.file_type().is_symlink() && meta.len() <= cap,
            "regular bounded native trace",
        )?;
        let mut file = BufReader::with_capacity(65536, File::open(p).map_err(io)?);
        let mut count = 0usize;
        let mut h = BTreeMap::new();
        fn line(f: &mut BufReader<File>, n: &mut usize) -> Result<String> {
            let mut bytes = Vec::new();
            (&mut *f)
                .take(4097)
                .read_until(b'\n', &mut bytes)
                .map_err(io)?;
            *n += bytes.len();
            need(
                !bytes.is_empty() && bytes.len() <= 4096 && *n <= 32768,
                "bounded raw header",
            )?;
            String::from_utf8(bytes)
                .map(|s| s.trim_end_matches(['\r', '\n']).into())
                .map_err(|_| invalid("ASCII native header"))
        }
        loop {
            let l = line(&mut file, &mut count)?;
            if l == "Variables:" {
                break;
            }
            let (k, v) = l
                .split_once(':')
                .ok_or_else(|| invalid("raw header syntax"))?;
            need(
                h.insert(k.to_string(), v.trim().to_string()).is_none(),
                "duplicate native header",
            )?;
        }
        let expected = [
            "Title",
            "Date",
            "Command",
            "Plotname",
            "Flags",
            "No. Variables",
            "No. Points",
        ]
        .into_iter()
        .collect::<BTreeSet<_>>();
        need(
            h.keys().map(String::as_str).collect::<BTreeSet<_>>() == expected
                && h["Flags"] == "real"
                && h["Plotname"] == "Transient Analysis"
                && h["Command"].starts_with("ngspice-44,"),
            "exact44 transient real header",
        )?;
        let vars: usize = h["No. Variables"]
            .parse()
            .map_err(|_| invalid("variable count"))?;
        let points: usize = h["No. Points"]
            .parse()
            .map_err(|_| invalid("point count"))?;
        need(
            vars == 52 && (minimum..=maximum).contains(&points),
            "complete52-vector/point bounds",
        )?;
        let mut columns = Vec::new();
        for i in 0..52 {
            let l = line(&mut file, &mut count)?;
            let v = l.split_whitespace().collect::<Vec<_>>();
            need(
                v.len() == 3 && v[0] == i.to_string() && !columns.iter().any(|(n, _)| n == v[1]),
                "source variable identity",
            )?;
            columns.push((v[1].into(), v[2].into()));
        }
        need(
            line(&mut file, &mut count)? == "Binary:",
            "binary RAW marker",
        )?;
        need(
            meta.len() == count as u64 + points as u64 * 52 * 8,
            "exact native binary extent; no missing or padded rows",
        )?;
        Ok(Self {
            file,
            columns,
            points,
            read: 0,
            bytes: meta.len(),
        })
    }
    pub fn next(&mut self) -> Result<Option<Row>> {
        if self.read == self.points {
            return Ok(None);
        }
        let mut b = [0u8; 416];
        self.file.read_exact(&mut b).map_err(io)?;
        let values =
            std::array::from_fn(|i| f64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap()));
        metaclaw_circuit::finite(&values)?;
        let row = Row {
            index: self.read,
            values,
        };
        self.read += 1;
        Ok(Some(row))
    }
}
pub struct Mapping {
    pub state: [usize; 35],
    pub caps: [usize; 7],
    pub aux: usize,
    pub temp: usize,
}
impl Mapping {
    pub fn new(columns: &[(String, String)]) -> Result<Self> {
        let mut expected = BTreeMap::new();
        expected.insert("time".to_string(), "time");
        let mut names = std::array::from_fn::<_, 35, _>(|i| format!("v(n{i})"));
        for (i, s) in [
            "collector",
            "collci",
            "base",
            "basebi",
            "emitter",
            "basebp",
            "substrate",
            "xf1",
            "xf2",
        ]
        .iter()
        .enumerate()
        {
            names[20 + i] = format!("v(qcore#{s})");
        }
        names[29] = "v(dt)".into();
        for (i, n) in ["lex", "lbx", "lcx", "lb", "lc"].iter().enumerate() {
            names[15 + i] = format!("{n}#branch");
        }
        for (i, n) in ["lbiasb", "lbiasc", "vcc", "vbb", "vrf"].iter().enumerate() {
            names[30 + i] = format!("{n}#branch");
        }
        for (i, n) in names.iter().enumerate() {
            expected.insert(
                n.clone(),
                if (15..20).contains(&i) || i >= 30 {
                    "current"
                } else {
                    "voltage"
                },
            );
        }
        for n in ["v(w_lbiasb)", "v(w_lbiasc)", "v(@qcore[temp])"] {
            expected.insert(n.into(), "voltage");
        }
        expected.insert("qcore#branch".into(), "current");
        for n in ["ic", "ib", "ie", "is"] {
            expected.insert(format!("@qcore[{n}]"), "current");
        }
        expected.insert("@qcore[p]".into(), "power");
        let caps = ["ccspar", "cbepck", "cbcpck", "ccepck", "cbl", "cin", "cout"]
            .map(|s| format!("@{s}[i]"));
        for n in &caps {
            expected.insert(n.clone(), "current");
        }
        let actual = columns
            .iter()
            .map(|(a, b)| (a.clone(), b.as_str()))
            .collect::<BTreeMap<_, _>>();
        need(
            actual == expected,
            "all52 exact native names/types; no aliases/casefold/unit guesses",
        )?;
        let index = |n: &str| {
            columns
                .iter()
                .position(|(a, _)| a == n)
                .ok_or_else(|| invalid("native source coordinate missing"))
        };
        Ok(Self {
            state: std::array::from_fn(|i| index(&names[i]).unwrap()),
            caps: std::array::from_fn(|i| index(&caps[i]).unwrap()),
            aux: index("qcore#branch")?,
            temp: index("v(@qcore[temp])")?,
        })
    }
    pub fn x(&self, r: &Row) -> [f64; 35] {
        std::array::from_fn(|i| r.values[self.state[i]])
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn columns() -> Vec<(String, String)> {
        let mut a = vec![("time".into(), "time".into())];
        for i in 0..15 {
            a.push((format!("v(n{i})"), "voltage".into()));
        }
        for k in [
            "collector",
            "collci",
            "base",
            "basebi",
            "emitter",
            "basebp",
            "substrate",
            "xf1",
            "xf2",
        ] {
            a.push((format!("v(qcore#{k})"), "voltage".into()));
        }
        a.push(("v(dt)".into(), "voltage".into()));
        for k in [
            "lex", "lbx", "lcx", "lb", "lc", "lbiasb", "lbiasc", "vcc", "vbb", "vrf", "qcore",
        ] {
            a.push((format!("{k}#branch"), "current".into()));
        }
        for k in ["v(w_lbiasb)", "v(w_lbiasc)", "v(@qcore[temp])"] {
            a.push((k.into(), "voltage".into()));
        }
        for k in ["ic", "ib", "ie", "is"] {
            a.push((format!("@qcore[{k}]"), "current".into()));
        }
        a.push(("@qcore[p]".into(), "power".into()));
        for k in ["ccspar", "cbepck", "cbcpck", "ccepck", "cbl", "cin", "cout"] {
            a.push((format!("@{k}[i]"), "current".into()));
        }
        assert_eq!(a.len(), 52);
        a
    }
    struct Temp(PathBuf);
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }
    fn fixture(edit: impl FnOnce(&mut Vec<u8>)) -> Temp {
        let p = std::env::temp_dir().join(format!(
            "bfq-raw-{}-{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut s = String::from(
            "Title: fixed source fixture\nDate: fixed\nCommand: ngspice-44, official format\nPlotname: Transient Analysis\nFlags: real\nNo. Variables: 52\nNo. Points: 3\nVariables:\n",
        );
        for (i, (n, t)) in columns().iter().enumerate() {
            s += &format!("\t{i}\t{n}\t{t}\n");
        }
        s += "Binary:\n";
        let mut b = s.into_bytes();
        for r in 0..3 {
            for c in 0..52 {
                b.extend_from_slice(
                    &(if c == 0 { r as f64 * 1e-12 } else { c as f64 }).to_le_bytes(),
                );
            }
        }
        edit(&mut b);
        fs::write(&p, b).unwrap();
        Temp(p)
    }
    #[test]
    fn exact_binary_source_and_full35_mapping() {
        let t = fixture(|_| {});
        let mut r = Reader::open(&t.0, 65536).unwrap();
        let m = Mapping::new(&r.columns).unwrap();
        for i in 0..3 {
            let p = r.next().unwrap().unwrap();
            assert_eq!(p.index, i);
            assert_eq!(m.x(&p)[0], 1.);
            assert_eq!(m.x(&p)[14], 15.);
            assert_eq!(m.x(&p)[29], 25.);
        }
        assert!(r.next().unwrap().is_none());
    }
    #[test]
    fn every_name_type_and_missing_coordinate_refuses() {
        let a = columns();
        Mapping::new(&a).unwrap();
        for i in 0..52 {
            let mut b = a.clone();
            b[i].1 = "wrong_unit".into();
            assert!(Mapping::new(&b).is_err());
            let mut b = a.clone();
            b[i].0.push('x');
            assert!(Mapping::new(&b).is_err());
        }
        assert!(Mapping::new(&a[..51]).is_err());
    }
    #[test]
    fn truncated_padded_and_nonfinite_refuse() {
        for delta in [-1, 1] {
            let t = fixture(|b| {
                if delta < 0 {
                    b.pop();
                } else {
                    b.push(0);
                }
            });
            assert!(Reader::open(&t.0, 65536).is_err());
        }
        let t = fixture(|b| {
            let n = b.len();
            b[n - 8..].copy_from_slice(&f64::NAN.to_le_bytes());
        });
        let mut r = Reader::open(&t.0, 65536).unwrap();
        r.next().unwrap();
        r.next().unwrap();
        assert!(r.next().is_err());
    }
    #[test]
    fn body_cap_and_header_count_refuse() {
        let t = fixture(|_| {});
        assert!(Reader::open(&t.0, 1).is_err());
        let t = fixture(|b| {
            let at = b.windows(13).position(|w| w == b"Variables: 52").unwrap();
            b[at + 12] = b'1';
        });
        assert!(Reader::open(&t.0, 65536).is_err());
    }
    #[test]
    fn two_rows_are_diagnostic_only() {
        let t = fixture(|b| {
            let pos = b.windows(12).position(|x| x == b"No. Points: ").unwrap() + 12;
            b[pos] = b'2';
            b.truncate(b.len() - 52 * 8);
        });
        assert!(Reader::open(&t.0, 65536).is_err());
        let mut r = Reader::open_startup_pair(&t.0, 65536).unwrap();
        assert_eq!(r.points, 2);
        r.next().unwrap();
        r.next().unwrap();
        assert!(r.next().unwrap().is_none());
        let t = fixture(|_| {});
        assert!(Reader::open_startup_pair(&t.0, 65536).is_err());
    }
}
