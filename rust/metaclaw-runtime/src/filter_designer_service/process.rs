//! One serialized pipe transaction at a time, including a timeout on blocked writes.
use super::Resolved;
use serde_json::Value;
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    process::{Child, Command, Stdio},
    sync::{
        Mutex, PoisonError,
        mpsc::{self, Receiver, SyncSender},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

// The Python YAML encoder admits 64 MiB before base64 plus envelope overhead.
const MAX_LINE: usize = 96 << 20;

/// Names of environment variables withheld from production children started
/// through `std::process::Command` (RS-2/RT-014). `serve` registers the variable
/// in which its launcher passed the control token (`token_env`) before anything
/// is started. `LensProcess` uses `CreateProcessW` without an environment block
/// and remains outside this helper's scope. Only names are kept here; no value
/// is read. The runtime's own environment is not changed.
static WITHHELD: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Registers `name` as withheld at the starts that call `remove_withheld`.
/// Registering a name again, or one that names no variable, changes nothing a
/// child sees.
pub(crate) fn withhold_from_children(name: &str) {
    let mut names = WITHHELD.lock().unwrap_or_else(PoisonError::into_inner);
    if !names.iter().any(|n| n == name) {
        names.push(name.to_owned());
    }
}

/// Removes every withheld variable from the environment `command` will give
/// its child.
pub(crate) fn remove_withheld(command: &mut Command) {
    for name in WITHHELD
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
    {
        command.env_remove(name);
    }
}

fn read_line(reader: &mut impl BufRead, limit: usize) -> Option<Value> {
    let mut bytes = Vec::new();
    loop {
        let buffer = reader.fill_buf().ok()?;
        if buffer.is_empty() {
            return None;
        }
        let count = buffer
            .iter()
            .position(|b| *b == b'\n')
            .map_or(buffer.len(), |i| i + 1);
        if bytes.len().checked_add(count)? > limit {
            return None;
        }
        bytes.extend_from_slice(&buffer[..count]);
        reader.consume(count);
        if bytes.last() == Some(&b'\n') {
            return serde_json::from_slice(&bytes).ok();
        }
    }
}

pub(crate) struct Worker {
    child: Child,
    commands: Option<SyncSender<Value>>,
    replies: Receiver<Value>,
    io: Option<JoinHandle<()>>,
    reaped: bool,
    ready_schema: &'static str,
}
impl Worker {
    pub(crate) fn spawn(config: &Resolved) -> std::io::Result<Self> {
        fs::create_dir_all(&config.root)?;
        // Diagnostics stay local to the data root; each start replaces the previous log.
        let stderr = fs::File::create(config.root.join("worker.stderr.log"))?;
        let mut command = Command::new(&config.python);
        let launch = format!("import runpy,sys;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('{}',run_name='__main__')", config.module);
        command
            // -B: never write bytecode into the installed, manifest-listed package.
            .args(["-I", "-B", "-c", &launch])
            .arg(&config.package)
            .arg("--root")
            .arg(&config.root)
            .current_dir(&config.root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::from(stderr));
        remove_withheld(&mut command);
        if config.installed_geometry {
            for name in ["METACLAW_GEOMETRY_PYTHON", "PXR_PLUGINPATH_NAME", "OMNISOLID_PLUGIN_PATH"] {
                command.env_remove(name);
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000);
        }
        let mut child = command.spawn()?;
        let mut stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let (commands, requests) = mpsc::sync_channel::<Value>(1);
        let (events, replies) = mpsc::sync_channel(1);
        let pump = thread::Builder::new()
            .name(format!("{}-stdio", config.module))
            .spawn(move || {
                let mut reader = BufReader::new(stdout);
                let Some(ready) = read_line(&mut reader, 8192) else {
                    return;
                };
                if events.try_send(ready).is_err() {
                    return;
                }
                while let Ok(request) = requests.recv() {
                    if serde_json::to_writer(&mut stdin, &request).is_err()
                        || stdin.write_all(b"\n").is_err()
                        || stdin.flush().is_err()
                    {
                        break;
                    }
                    let Some(reply) = read_line(&mut reader, MAX_LINE) else {
                        break;
                    };
                    if events.try_send(reply).is_err() {
                        break;
                    }
                }
            });
        let pump = match pump {
            Ok(pump) => pump,
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(error);
            }
        };
        Ok(Self {
            child,
            commands: Some(commands),
            replies,
            io: Some(pump),
            reaped: false,
            ready_schema: config.ready_schema,
        })
    }
    pub(crate) fn ready(&mut self, timeout: Duration) -> bool {
        self.replies.recv_timeout(timeout).is_ok_and(|v| {
            v["schema"] == self.ready_schema
                && v["ready"] == true
                && v["pid"].as_u64() == Some(self.child.id() as u64)
        }) && self.child.try_wait().is_ok_and(|s| s.is_none())
    }
    pub(crate) fn alive(&mut self) -> bool {
        self.child.try_wait().is_ok_and(|status| status.is_none())
    }
    /// The owned child's process id (valid while this owner holds the child).
    pub(crate) fn id(&self) -> u32 {
        self.child.id()
    }
    pub(crate) fn exchange(&mut self, request: &Value, timeout: Duration) -> Option<Value> {
        if self.child.try_wait().ok()?.is_some() {
            return None;
        }
        self.commands.as_ref()?.try_send(request.clone()).ok()?;
        self.replies.recv_timeout(timeout).ok()
    }
    pub(crate) fn close(&mut self) -> bool {
        if self.reaped {
            return true;
        }
        self.commands.take();
        let deadline = Instant::now() + Duration::from_millis(250);
        while Instant::now() < deadline {
            match self.child.try_wait() {
                Ok(Some(_)) => {
                    self.reaped = true;
                    break;
                }
                Ok(None) => thread::sleep(Duration::from_millis(10)),
                Err(_) => break,
            }
        }
        if !self.reaped {
            if self.child.kill().is_err() && !self.child.try_wait().is_ok_and(|s| s.is_some()) {
                return false;
            }
            self.reaped = self.child.wait().is_ok();
        }
        if self.reaped
            && let Some(pump) = self.io.take()
        {
            let _ = pump.join();
        }
        self.reaped
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        self.close();
    }
}
