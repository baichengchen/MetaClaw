//! Durable NumPy/ZIP output, interoperable with retained evidence consumers.
//! ZIP CRC is the format's internal integrity field, not an external audit gate.
use metaclaw_harp::observe::Complex64;
use std::{
    fs::File,
    io::{self, Write},
    path::Path,
};
use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};

pub struct Npz {
    writer: ZipWriter<File>,
}
impl Npz {
    pub fn create(path: &Path) -> io::Result<Self> {
        Ok(Self {
            writer: ZipWriter::new(File::create_new(path)?),
        })
    }
    fn header(
        &mut self,
        name: &str,
        dtype: &str,
        shape: &[usize],
        width: usize,
        count: usize,
    ) -> io::Result<()> {
        if name.is_empty()
            || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            || shape.iter().try_fold(1usize, |a, b| a.checked_mul(*b)) != Some(count)
        {
            return Err(io::Error::other("array name/shape"));
        }
        count
            .checked_mul(width)
            .ok_or_else(|| io::Error::other("array overflow"))?;
        self.writer.start_file(
            format!("{name}.npy"),
            SimpleFileOptions::default().compression_method(CompressionMethod::Stored),
        )?;
        let dims = match shape {
            [] => String::new(),
            [x] => format!("{x},"),
            _ => shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", "),
        };
        let mut h = format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': ({dims}), }}");
        let pad = (64 - (10 + h.len() + 1) % 64) % 64;
        h.extend(std::iter::repeat_n(' ', pad));
        h.push('\n');
        let size = u16::try_from(h.len()).map_err(|_| io::Error::other("NPY header too large"))?;
        self.writer.write_all(b"\x93NUMPY\x01\x00")?;
        self.writer.write_all(&size.to_le_bytes())?;
        self.writer.write_all(h.as_bytes())
    }
    pub fn f64(&mut self, name: &str, shape: &[usize], values: &[f64]) -> io::Result<()> {
        if values.iter().any(|x| !x.is_finite()) {
            return Err(io::Error::other("nonfinite array"));
        }
        self.header(name, "<f8", shape, 8, values.len())?;
        for chunk in values.chunks(8192) {
            let b: Vec<_> = chunk.iter().flat_map(|x| x.to_le_bytes()).collect();
            self.writer.write_all(&b)?;
        }
        Ok(())
    }
    pub fn bools(&mut self, name: &str, shape: &[usize], values: &[bool]) -> io::Result<()> {
        self.header(name, "|b1", shape, 1, values.len())?;
        for chunk in values.chunks(8192) {
            self.writer
                .write_all(&chunk.iter().map(|v| u8::from(*v)).collect::<Vec<_>>())?;
        }
        Ok(())
    }
    pub fn f32(&mut self, name: &str, shape: &[usize], values: &[f64]) -> io::Result<()> {
        if values.iter().any(|x| !(*x as f32).is_finite()) {
            return Err(io::Error::other("nonfinite array"));
        }
        self.header(name, "<f4", shape, 4, values.len())?;
        for chunk in values.chunks(8192) {
            let b: Vec<_> = chunk
                .iter()
                .flat_map(|x| (*x as f32).to_le_bytes())
                .collect();
            self.writer.write_all(&b)?;
        }
        Ok(())
    }
    pub fn ids(&mut self, name: &str, shape: &[usize], values: &[usize]) -> io::Result<()> {
        self.header(name, "<i8", shape, 8, values.len())?;
        for x in values {
            self.writer.write_all(
                &i64::try_from(*x)
                    .map_err(|_| io::Error::other("index overflow"))?
                    .to_le_bytes(),
            )?;
        }
        Ok(())
    }
    pub fn complex(&mut self, name: &str, shape: &[usize], values: &[Complex64]) -> io::Result<()> {
        if values
            .iter()
            .any(|x| !x.re.is_finite() || !x.im.is_finite())
        {
            return Err(io::Error::other("nonfinite complex array"));
        }
        self.header(name, "<c16", shape, 16, values.len())?;
        for chunk in values.chunks(4096) {
            let mut b = Vec::with_capacity(16 * chunk.len());
            for x in chunk {
                b.extend(x.re.to_le_bytes());
                b.extend(x.im.to_le_bytes());
            }
            self.writer.write_all(&b)?;
        }
        Ok(())
    }
    pub fn strings(&mut self, name: &str, shape: &[usize], values: &[String]) -> io::Result<()> {
        let n = values
            .iter()
            .map(|s| s.chars().count())
            .max()
            .unwrap_or(1)
            .max(1);
        self.header(name, &format!("<U{n}"), shape, 4 * n, values.len())?;
        for s in values {
            let mut chars = s.chars().map(u32::from).collect::<Vec<_>>();
            chars.resize(n, 0);
            for c in chars {
                self.writer.write_all(&c.to_le_bytes())?;
            }
        }
        Ok(())
    }
    pub fn finish(self) -> io::Result<()> {
        self.writer.finish()?.sync_all()
    }
}

pub fn write_json(path: &Path, value: &serde_json::Value) -> io::Result<()> {
    write_json_file(path, value)?.sync_all()
}

fn write_json_file(path: &Path, value: &serde_json::Value) -> io::Result<File> {
    let mut f = std::io::BufWriter::with_capacity(1 << 16, File::create_new(path)?);
    serde_json::to_writer_pretty(&mut f, value)?;
    f.write_all(b"\n")?;
    f.into_inner().map_err(|error| error.into_error())
}

enum Flush {
    File(File),
    Fence(std::sync::mpsc::SyncSender<io::Result<()>>),
}

/// Receipt writes keep create-only ownership on the caller. One background
/// thread performs their syncs in order, and publication fences the queue.
pub(crate) struct ReceiptFlusher {
    tx: Option<std::sync::mpsc::SyncSender<Flush>>,
    thread: Option<std::thread::JoinHandle<()>>,
    pending: bool,
}

impl ReceiptFlusher {
    pub fn new() -> io::Result<Self> {
        Self::new_with(|file| file.sync_all())
    }

    fn new_with(mut sync: impl FnMut(&File) -> io::Result<()> + Send + 'static) -> io::Result<Self> {
        let (tx, rx) = std::sync::mpsc::sync_channel(8);
        let thread = std::thread::Builder::new().name("scene-receipt-sync".into()).spawn(move || {
            let mut failure = None;
            while let Ok(message) = rx.recv() {
                match message {
                    Flush::File(file) => {
                        if let Err(error) = sync(&file) { failure.get_or_insert(error); }
                    }
                    Flush::Fence(done) => { let _ = done.send(failure.take().map_or(Ok(()), Err)); }
                }
            }
        })?;
        Ok(Self { tx: Some(tx), thread: Some(thread), pending: false })
    }

    pub fn write(&mut self, path: &Path, value: &serde_json::Value) -> io::Result<()> {
        let file = write_json_file(path, value)?;
        self.tx.as_ref().unwrap().send(Flush::File(file))
            .map_err(|_| io::Error::other("receipt flusher unavailable"))?;
        self.pending = true;
        Ok(())
    }

    pub fn fence(&mut self) -> io::Result<()> {
        if !self.pending { return Ok(()); }
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        self.tx.as_ref().unwrap().send(Flush::Fence(tx))
            .map_err(|_| io::Error::other("receipt flusher unavailable"))?;
        self.pending = false;
        rx.recv().map_err(|_| io::Error::other("receipt fence unavailable"))?
    }
}

impl Drop for ReceiptFlusher {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(thread) = self.thread.take() { let _ = thread.join(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn publication_fence_waits_for_receipt_sync_and_propagates_failure() {
        let root = std::env::temp_dir().join(format!("receipt-sync-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let (entered, notify) = std::sync::mpsc::sync_channel(0);
        let (release, blocked) = std::sync::mpsc::sync_channel(0);
        let mut queue = ReceiptFlusher::new_with(move |_| {
            entered.send(()).unwrap();
            blocked.recv().unwrap();
            Err(io::Error::other("injected receipt sync failure"))
        }).unwrap();
        queue.write(&root.join("case.json"), &serde_json::json!({"scene":1})).unwrap();
        notify.recv().unwrap();
        let (finished, check) = std::sync::mpsc::sync_channel(1);
        let publish = std::thread::spawn(move || { finished.send(queue.fence()).unwrap(); });
        assert!(check.recv_timeout(std::time::Duration::from_millis(20)).is_err());
        release.send(()).unwrap();
        assert_eq!(check.recv().unwrap().unwrap_err().to_string(), "injected receipt sync failure");
        publish.join().unwrap();
        std::fs::remove_file(root.join("case.json")).unwrap();
        std::fs::remove_dir(root).unwrap();
    }
    #[test]
    #[ignore = "requires retained D1 scene, candidate and settings via GPUFIX_D1"]
    fn retained_case_json_matches_unbuffered_bytes() {
        let input = std::path::PathBuf::from(std::env::var_os("GPUFIX_D1").expect("GPUFIX_D1"));
        let read = |name| -> serde_json::Value {
            serde_json::from_reader(File::open(input.join(name)).unwrap()).unwrap()
        };
        let model = serde_json::json!({
            "scene":read("scene.json"),"solver":"harp_v1",
            "candidate":read("candidate.json"),"settings":read("settings.json")
        });
        let root = std::env::current_dir().unwrap().join("tmp");
        std::fs::create_dir_all(&root).unwrap();
        let old = root.join(format!("gpufix-old-case-{}.json", std::process::id()));
        let new = root.join(format!("gpufix-new-case-{}.json", std::process::id()));
        let mut file = File::create_new(&old).unwrap();
        serde_json::to_writer_pretty(&mut file, &model).unwrap();
        file.write_all(b"\n").unwrap();
        file.sync_all().unwrap();
        drop(file);
        write_json(&new, &model).unwrap();
        assert_eq!(std::fs::read(&old).unwrap(), std::fs::read(&new).unwrap());
        std::fs::remove_file(old).unwrap();
        std::fs::remove_file(new).unwrap();
    }
    #[test]
    fn npy_header_shape_and_unicode() {
        let p = std::env::temp_dir().join(format!("metaclaw-array-{}.npz", std::process::id()));
        let mut n = Npz::create(&p).unwrap();
        n.complex("field", &[1], &[Complex64 { re: 1., im: -2. }])
            .unwrap();
        n.strings("region", &[1], &["air_near".into()]).unwrap();
        n.finish().unwrap();
        let mut z = zip::ZipArchive::new(File::open(&p).unwrap()).unwrap();
        assert_eq!(z.len(), 2);
        use std::io::Read;
        let mut b = Vec::new();
        z.by_name("field.npy").unwrap().read_to_end(&mut b).unwrap();
        assert_eq!(&b[..8], b"\x93NUMPY\x01\x00");
        assert_eq!(b.len() % 64, 16);
        drop(z);
        std::fs::remove_file(p).unwrap();
    }
}
