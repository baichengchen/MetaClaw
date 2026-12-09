//! Durable ownership of one client session directory.
//!
//! [`create`] makes a new directory with a create-only manifest. The manifest
//! binds the session identity to its canonical location, the interpreter, the
//! Python source root and the worker package source (SHA-256 per module). A
//! live client holds an exclusive lock on `session.lock`. [`reopen`] admits a
//! directory only when all of these hold:
//! * its manifest binds the same configuration;
//! * no live client holds the lock;
//! * all its records belong to the session;
//! * every launched command was concluded, or the caller names it.
//!
//! A directory without a manifest is retained and never adopted. Nothing here
//! starts, attaches to, signals or stops a process.

use crate::API_VERSION;
use crate::client::{REPLY_FILE, WORKER_MODULE, WorkerConfig, write_new};
use crate::ledger::OperationLedger;
use crate::protocol::{Command, MAX_MESSAGE_BYTES, REPLY_SCHEMA, decode_command, is_identifier};
use metaclaw_contracts::{ApiError, ErrorCode, OwnerIdentity};
use metaclaw_runtime::{ProcessIdentity, WorkerReceipt, WorkerSpec};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions, TryLockError},
    io::{ErrorKind, Read},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

const SCHEMA: &str = "metaclaw.hfss.client-session/1";
const MANIFEST: &str = "session.json";
const LOCK: &str = "session.lock";
const MAX_MANIFEST_BYTES: u64 = 64 * 1024;
pub(crate) const COMMANDS: &str = "commands";
pub(crate) const RUNS: &str = "runs";
pub(crate) const LEDGER: &str = "ledger";
/// The worker package the source binding covers.
const PACKAGE: &str = "metaclaw_solvers/hfss";
/// Run-directory records written by `metaclaw-runtime`.
const RECEIPT: &str = "receipt.json";

/// FIPS 180-4 SHA-256 round constants and initial hash value.
const ROUND: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];
const INITIAL: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// Create-only binding of one session directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: String,
    session_id: String,
    api_version: String,
    /// Canonical session directory; a moved or copied session names another.
    session_root: String,
    /// Canonical interpreter.
    python: String,
    /// Canonical Python source root.
    python_root: String,
    /// SHA-256 of each `metaclaw_solvers/hfss/*.py` module, by file name.
    worker_source: BTreeMap<String, String>,
    created_unix_ms: u64,
}

/// Exclusive ownership of a session directory by one live client. The OS
/// releases it with the process; dropping it unlocks explicitly.
#[derive(Debug)]
pub(crate) struct SessionLock(File);

impl Drop for SessionLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

/// A session directory reopened by one live client.
pub(crate) struct Reopened {
    pub(crate) session_id: String,
    pub(crate) lock: SessionLock,
    pub(crate) ledger: OperationLedger,
    /// Highest identifier sequence any earlier client of this session used.
    pub(crate) sequence: u64,
    /// Acknowledgement admits recovery, but does not reap an earlier worker.
    pub(crate) unreaped_requests: Vec<String>,
}

fn ownership(message: impl Into<String>) -> ApiError {
    ApiError::new(ErrorCode::OwnershipMismatch, message)
}

fn malformed(message: impl Into<String>) -> ApiError {
    ApiError::new(ErrorCode::ProtocolMismatch, message)
}

pub(crate) fn acquire(path: &Path, create: bool) -> Result<SessionLock, ApiError> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(create)
        .open(path)?;
    match file.try_lock() {
        Ok(()) => Ok(SessionLock(file)),
        Err(TryLockError::WouldBlock) => Err(ApiError::new(
            ErrorCode::ResourceUnavailable,
            "the HFSS session is owned by a live client; close or drop that client first",
        )),
        Err(TryLockError::Error(error)) => Err(error.into()),
    }
}

fn linked(metadata: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        // Junctions are reparse points even when not reported as symlinks.
        metadata.file_type().is_symlink() || metadata.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    {
        metadata.file_type().is_symlink()
    }
}

/// Metadata of `path` without following links; a link or reparse point is refused.
fn unlinked(path: &Path) -> Result<Option<fs::Metadata>, ApiError> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    if linked(&metadata) {
        let shown = path.display();
        return Err(ownership(format!("linked session member: {shown}")));
    }
    Ok(Some(metadata))
}

fn unlinked_file(path: &Path) -> Result<bool, ApiError> {
    Ok(unlinked(path)?.is_some_and(|item| item.is_file()))
}

fn unlinked_dir(path: &Path) -> Result<bool, ApiError> {
    Ok(unlinked(path)?.is_some_and(|item| item.is_dir()))
}

fn canonical(path: &Path) -> Result<String, ApiError> {
    fs::canonicalize(path)?
        .into_os_string()
        .into_string()
        .map_err(|_| ApiError::invalid("session paths must be UTF-8"))
}

/// SHA-256 of every Python module directly in the worker package, by name.
/// The managed host and native runtime keep their own frozen source snapshots.
fn worker_source(python_root: &Path) -> Result<BTreeMap<String, String>, ApiError> {
    let mut digests = BTreeMap::new();
    for item in fs::read_dir(python_root.join(PACKAGE))? {
        let path = item?.path();
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if !name.ends_with(".py") || !unlinked_file(&path)? {
            continue;
        }
        digests.insert(name.to_string(), sha256_hex(&fs::read(&path)?));
    }
    Ok(digests)
}

/// FIPS 180-4 SHA-256 of `bytes` as lowercase hex.
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    let mut message = bytes.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&(bytes.len() as u64).wrapping_mul(8).to_be_bytes());
    let mut state = INITIAL;
    for block in message.as_chunks::<64>().0 {
        let mut schedule = [0u32; 64];
        for (word, chunk) in schedule.iter_mut().zip(block.as_chunks::<4>().0) {
            *word = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for index in 16..64 {
            let early = schedule[index - 15];
            let late = schedule[index - 2];
            let sigma0 = early.rotate_right(7) ^ early.rotate_right(18) ^ (early >> 3);
            let sigma1 = late.rotate_right(17) ^ late.rotate_right(19) ^ (late >> 10);
            schedule[index] = schedule[index - 16]
                .wrapping_add(sigma0)
                .wrapping_add(schedule[index - 7])
                .wrapping_add(sigma1);
        }
        // `v` holds the working variables a..h of FIPS 180-4.
        let mut v = state;
        for (constant, word) in ROUND.into_iter().zip(schedule) {
            let sum1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let choice = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let first = v[7]
                .wrapping_add(sum1)
                .wrapping_add(choice)
                .wrapping_add(constant)
                .wrapping_add(word);
            let sum0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let majority = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let second = sum0.wrapping_add(majority);
            v = [
                first.wrapping_add(second),
                v[0],
                v[1],
                v[2],
                v[3].wrapping_add(first),
                v[4],
                v[5],
                v[6],
            ];
        }
        for (value, added) in state.iter_mut().zip(v) {
            *value = value.wrapping_add(added);
        }
    }
    state.iter().map(|word| format!("{word:08x}")).collect()
}

/// Create a new session directory bound to `config`; returns its identity and lock.
pub(crate) fn create(config: &WorkerConfig) -> Result<(String, SessionLock), ApiError> {
    let root = &config.session_root;
    fs::create_dir(root)?;
    for name in [COMMANDS, RUNS, LEDGER] {
        fs::create_dir(root.join(name))?;
    }
    // Locked before the manifest exists, so no other client can adopt it.
    let lock = acquire(&root.join(LOCK), true)?;
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| ApiError::new(ErrorCode::Io, error.to_string()))?;
    let nanos = created.as_nanos();
    let session_id = format!("hfss-session-{nanos}-{}", std::process::id());
    let manifest = Manifest {
        schema: SCHEMA.to_string(),
        session_id: session_id.clone(),
        api_version: API_VERSION.to_string(),
        session_root: canonical(root)?,
        python: canonical(&config.python)?,
        python_root: canonical(&config.python_root)?,
        worker_source: worker_source(&config.python_root)?,
        created_unix_ms: u64::try_from(created.as_millis()).unwrap_or(u64::MAX),
    };
    let raw = serde_json::to_vec_pretty(&manifest)?;
    write_new(&root.join(MANIFEST), &raw)?;
    Ok((session_id, lock))
}

/// Reopen the session at `config.session_root` for one live client; `named`
/// must list exactly its launched commands that no owner concluded.
pub(crate) fn reopen(config: &WorkerConfig, named: &[String]) -> Result<Reopened, ApiError> {
    let root = &config.session_root;
    let Some(metadata) = unlinked(root)? else {
        return Err(ApiError::invalid(
            "no session directory exists at session_root",
        ));
    };
    let manifest_path = root.join(MANIFEST);
    if !metadata.is_dir() || !unlinked_file(&manifest_path)? {
        // Directories from before ownership manifests are retained, never adopted.
        return Err(ownership(
            "the directory is not a bound HFSS session; it is never adopted",
        ));
    }
    let lock_path = root.join(LOCK);
    if !unlinked_file(&lock_path)? {
        return Err(malformed("the session has no lock file"));
    }
    let lock = acquire(&lock_path, false)?;
    let manifest = read_manifest(&manifest_path)?;
    bind(&manifest, config)?;
    for name in [COMMANDS, RUNS, LEDGER] {
        if !unlinked_dir(&root.join(name))? {
            return Err(malformed("the session layout is incomplete"));
        }
    }
    let session_id = manifest.session_id;
    let ledger = OperationLedger::durable(root.join(LEDGER))?;
    let mut sequence = 0;
    for record in ledger.records()? {
        let key = record.operation_key;
        let reservation = ledger.reservation(&key)?;
        let Some(command) = reservation
            .as_ref()
            .and_then(|item| item.command.as_ref())
            .filter(|command| command.session_id == session_id)
        else {
            return Err(ownership(format!("operation {key} is not this session's")));
        };
        if reservation
            .as_ref()
            .and_then(|item| item.reply.as_ref())
            .is_some_and(|reply| !reply.answers(command))
        {
            return Err(ownership(format!(
                "operation {key} has another command's reply"
            )));
        }
        sequence = sequence.max(numbered(&key, &session_id, "-operation-"));
        sequence = sequence.max(numbered(&command.request_id, &session_id, "-request-"));
    }
    let mut commands = BTreeMap::new();
    for item in fs::read_dir(root.join(COMMANDS))? {
        let (name, path) = entry(item?)?;
        sequence = sequence.max(numbered(&name, &session_id, "-request-"));
        let file = path.join("command.json");
        if unlinked(&file)?.is_none() {
            // A launch that failed before writing its command started nothing.
            continue;
        }
        let command = read_command(&file)?;
        if command.request_id != name || command.session_id != session_id {
            return Err(ownership(format!("command {name} is not this session's")));
        }
        commands.insert(name, command);
    }
    let mut unconcluded = BTreeSet::new();
    for item in fs::read_dir(root.join(RUNS))? {
        let (name, path) = entry(item?)?;
        sequence = sequence.max(numbered(&name, &session_id, "-request-"));
        let Some(command) = commands.get(&name) else {
            return Err(malformed(format!("run {name} has no command record")));
        };
        if !concluded(config, &path, command)? {
            unconcluded.insert(name);
        }
    }
    let named: BTreeSet<&str> = named.iter().map(String::as_str).collect();
    let pending: BTreeSet<&str> = unconcluded.iter().map(String::as_str).collect();
    if named != pending {
        let code = if pending.is_empty() {
            ErrorCode::InvalidInput
        } else {
            ErrorCode::ResourceUnavailable
        };
        let pending: Vec<&str> = pending.into_iter().collect();
        let message = format!(
            "launched commands [{}] were never concluded by an owner and may still be active; \
             they are not killed or relaunched and stay unknown; resume must name exactly them",
            pending.join(", ")
        );
        return Err(ApiError::new(code, message));
    }
    Ok(Reopened {
        session_id,
        lock,
        ledger,
        sequence,
        unreaped_requests: unconcluded.into_iter().collect(),
    })
}

fn read_manifest(path: &Path) -> Result<Manifest, ApiError> {
    let mut raw = Vec::new();
    File::open(path)?
        .take(MAX_MANIFEST_BYTES + 1)
        .read_to_end(&mut raw)?;
    if raw.len() as u64 > MAX_MANIFEST_BYTES {
        return Err(malformed("the session manifest exceeds its bound"));
    }
    let manifest: Manifest =
        serde_json::from_slice(&raw).map_err(|_| malformed("the session manifest is malformed"))?;
    if manifest.schema != SCHEMA || !is_identifier(&manifest.session_id) {
        return Err(malformed("the session manifest differs from its schema"));
    }
    Ok(manifest)
}

/// The manifest must bind exactly this configuration at this location.
fn bind(manifest: &Manifest, config: &WorkerConfig) -> Result<(), ApiError> {
    if manifest.session_root != canonical(&config.session_root)? {
        // A moved or copied directory would be a second owner of one session.
        return Err(ownership("the session directory was moved or copied"));
    }
    if manifest.api_version != API_VERSION {
        return Err(malformed("another client API version opened this session"));
    }
    if manifest.python != canonical(&config.python)? {
        return Err(ownership("the session is bound to another interpreter"));
    }
    if manifest.python_root != canonical(&config.python_root)? {
        return Err(ownership("the session is bound to another source root"));
    }
    let source = worker_source(&config.python_root)?;
    let recorded = &manifest.worker_source;
    if *recorded != source {
        let names: BTreeSet<&String> = recorded.keys().chain(source.keys()).collect();
        let changed: Vec<&str> = names
            .into_iter()
            .filter(|name| recorded.get(*name) != source.get(*name))
            .map(String::as_str)
            .collect();
        let message = format!("worker source changed since open: {}", changed.join(", "));
        return Err(ownership(message));
    }
    Ok(())
}

/// One owned record directory: named by a request identifier, not linked.
fn entry(item: fs::DirEntry) -> Result<(String, PathBuf), ApiError> {
    let path = item.path();
    let name = item.file_name().into_string().unwrap_or_default();
    if !is_identifier(&name) || !unlinked_dir(&path)? {
        return Err(malformed("session records must be named directories"));
    }
    Ok((name, path))
}

fn read_command(path: &Path) -> Result<Command, ApiError> {
    let mut raw = Vec::new();
    File::open(path)?
        .take(MAX_MESSAGE_BYTES as u64 + 1)
        .read_to_end(&mut raw)?;
    decode_command(&raw)
}

/// The sequence number of an identifier this session generated, else 0.
fn numbered(identifier: &str, session_id: &str, kind: &str) -> u64 {
    identifier
        .strip_prefix(session_id)
        .and_then(|rest| rest.strip_prefix(kind))
        .and_then(|number| number.parse().ok())
        .unwrap_or(0)
}

/// Read existing runtime evidence without treating malformed, missing or
/// oversized records as proof. Linked records are refused outright.
fn runtime_record<T: DeserializeOwned>(path: &Path) -> Result<Option<T>, ApiError> {
    if !unlinked_file(path)? {
        return Ok(None);
    }
    let mut raw = Vec::new();
    File::open(path)?
        .take(MAX_MESSAGE_BYTES as u64 + 1)
        .read_to_end(&mut raw)?;
    if raw.len() > MAX_MESSAGE_BYTES {
        return Ok(None);
    }
    Ok(serde_json::from_slice(&raw).ok())
}

fn same_path(left: &Path, right: &Path) -> bool {
    matches!((fs::canonicalize(left), fs::canonicalize(right)), (Ok(a), Ok(b)) if a == b)
}

/// Only the bound runtime receipt proves that the IPC worker was reaped.
/// Output success and native recovery are separate facts. Historical launch
/// errors do not bind a process identity and therefore remain unresolved.
fn concluded(config: &WorkerConfig, run: &Path, command: &Command) -> Result<bool, ApiError> {
    let Some(spec): Option<WorkerSpec> = runtime_record(&run.join("request.json"))? else {
        return Ok(false);
    };
    let Some(process): Option<ProcessIdentity> = runtime_record(&run.join("process-started.json"))?
    else {
        return Ok(false);
    };
    let Some(receipt): Option<WorkerReceipt> = runtime_record(&run.join(RECEIPT))? else {
        return Ok(false);
    };
    let owner = OwnerIdentity {
        case_id: command.session_id.clone(),
        run_id: command.request_id.clone(),
        source_id: command
            .expected_source_sha256
            .clone()
            .unwrap_or_else(|| "unbound".into()),
        output_scope_id: command
            .output_scope_sha256
            .clone()
            .unwrap_or_else(|| "unbound".into()),
    };
    let command_path = config
        .session_root
        .join(COMMANDS)
        .join(&command.request_id)
        .join("command.json");
    let environment: BTreeMap<String, String> = [
        ("PYTHONPATH", ""),
        ("PYTHONDONTWRITEBYTECODE", "1"),
        ("PYTHONNOUSERSITE", "1"),
        ("PYTHONIOENCODING", "utf-8"),
    ]
    .into_iter()
    .map(|(key, value)| (key.into(), value.into()))
    .collect();
    let bound = spec.schema == "metaclaw.worker.request/1"
        && spec.owner == owner
        && receipt.owner == owner
        && spec.execution_kind == command.operation.expected_kind()
        && receipt.execution_kind == spec.execution_kind
        && same_path(&spec.executable, &config.python)
        && same_path(&spec.working_directory, &config.python_root)
        && same_path(&spec.run_directory, run)
        && spec.args.len() == 5
        && spec.args[..4] == ["-B", "-m", WORKER_MODULE, "--command"]
        && same_path(Path::new(&spec.args[4]), &command_path)
        && spec.environment == environment
        && !spec.leaf_worker
        && spec.cooperative_cancellation
        && spec.output.relative_path == Path::new(REPLY_FILE)
        && spec.output.pointer == "/schema"
        && spec.output.expected == REPLY_SCHEMA
        && receipt.schema == "metaclaw.worker.receipt/1"
        && receipt.cleanup.worker_reaped
        && process.pid != 0
        && process.parent_pid != 0
        && process.spawn_unix_ms != 0
        && same_path(&process.executable, &config.python)
        && receipt.process.pid == process.pid
        && receipt.process.parent_pid == process.parent_pid
        && receipt.process.executable == process.executable
        && receipt.process.spawn_unix_ms == process.spawn_unix_ms
        && receipt.process.os_creation_time_100ns == process.os_creation_time_100ns;
    Ok(bound)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_fips_180_4_examples() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            sha256_hex("a".repeat(1_000_000).as_bytes()),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn only_identifiers_this_session_generated_advance_its_sequence() {
        assert_eq!(numbered("s-1-request-41", "s-1", "-request-"), 41);
        assert_eq!(numbered("s-1-operation-7", "s-1", "-request-"), 0);
        assert_eq!(numbered("campaign-step-9", "s-1", "-operation-"), 0);
        assert_eq!(numbered("s-10-request-5", "s-1", "-request-"), 0);
    }
}
