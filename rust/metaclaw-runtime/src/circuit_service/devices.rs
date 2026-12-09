//! Live CUDA device inventory for layout planning (`GET /api/layout-em/capabilities`).
//!
//! The rows are a planner input, never an admission: the layout worker checks the requested
//! device and its free memory itself before it executes and has no CPU fallback. A row is
//! `{ordinal, name, free_bytes, total_bytes}` as the board planner's `device_inventory` reads it,
//! and the compute capability described below. The source is two bounded `nvidia-smi` queries,
//! the memory query and then the capability query; completed-job history (`observed_devices`)
//! is a separate report and is never used as current free memory.
//!
//! Each row also carries `compute_capability`: `"<major>.<minor>"` as the device reports it, or
//! `null` with the reason in `compute_capability_error`. It comes from a second, separate
//! bounded query, because an `nvidia-smi` that does not know a field refuses the whole call:
//! a capability that cannot be read never takes a row away and is never the memory query's
//! error (`device_probe.capability_error` stands beside `device_probe.error`). Unknown is
//! `null`, never zero and never a default. When the tool refuses the capability call, the
//! reason repeats the first line it printed (`Field "compute_cap" is not a valid field to
//! query.` from a tool older than the field), so that case can be told from a broken tool.
//!
//! Device order (HARP-040). `nvidia-smi` numbers devices by bus; CUDA numbers them fastest
//! first unless `CUDA_DEVICE_ORDER=PCI_BUS_ID`. With two GPUs a row's index is therefore a
//! worker's CUDA ordinal only under that order, and the rows used to be refused until the
//! user set the variable. The runtime now chooses the bus order itself: the first probe
//! writes `CUDA_DEVICE_ORDER=PCI_BUS_ID` into this runtime's own environment when the
//! variable is absent or empty, before any worker the inventory describes is started, and
//! workers inherit it. A value the user chose is never replaced; any other order, and any
//! `CUDA_VISIBLE_DEVICES`, still refuses the rows with its reason.
use super::{Result, storage};
use serde_json::{Value, json};
#[cfg(any(windows, test))]
use std::path::PathBuf;
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    io::Read,
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

/// One query must answer within this bound; the child is killed and reaped past it.
const PROBE_WALL: Duration = Duration::from_secs(3);
/// A reply is reused this long, so a burst of plan requests starts each query once.
const REUSE: Duration = Duration::from_secs(2);
const OUTPUT_MAX: u64 = 65536;
const DEVICES_MAX: usize = 64;
const MIB: u64 = 1 << 20;
const QUERY: [&str; 2] = [
    "--query-gpu=index,name,memory.free,memory.total",
    "--format=csv,noheader,nounits",
];
/// Asked by its own call, never added to `QUERY`: see the module text.
const CAPABILITY_QUERY: [&str; 2] = [
    "--query-gpu=index,compute_cap",
    "--format=csv,noheader,nounits",
];
/// Longest piece of a tool reply that a capability reason repeats.
const SHOWN_MAX: usize = 64;
/// The reason of a call that ended with a failure status. The memory query gives exactly this.
const FAILURE: &str = "nvidia-smi reported a failure";
/// The variable by which CUDA orders its devices, and the order `nvidia-smi` lists them in.
const DEVICE_ORDER: &str = "CUDA_DEVICE_ORDER";
const BUS_ORDER: &str = "PCI_BUS_ID";
const SCOPE: &str = "Planner input only: free memory at the observation time. The layout worker checks the device and its free memory itself before execution; no CPU fallback.";

pub(crate) struct Probe {
    program: OsString,
    /// Reads one variable of this runtime's environment, which its workers inherit.
    variable: fn(&str) -> Option<OsString>,
    last: Option<(Instant, Value)>,
}

impl Probe {
    pub(crate) fn new() -> Self {
        // Before the first inventory and so before any worker it describes: see the module text.
        pin_bus_order();
        Self {
            program: system_program(),
            variable: |name| std::env::var_os(name),
            last: None,
        }
    }
    /// A stand-in program and an empty environment, so tests start no system tool.
    #[cfg(test)]
    pub(super) fn with_program(program: PathBuf) -> Self {
        Self {
            program: program.into_os_string(),
            variable: |_| None,
            last: None,
        }
    }
    /// The stand-in's environment names the bus order, so more than one row is admitted.
    #[cfg(test)]
    pub(super) fn ordered_by_bus(mut self) -> Self {
        self.variable = |name| (name == "CUDA_DEVICE_ORDER").then(|| "PCI_BUS_ID".into());
        self
    }
    /// `{"devices":[...],"device_probe":{...}}`; a failed query gives no rows and its reason.
    /// The capability query runs only when there are rows to join it to; its own failure
    /// keeps every row and is `device_probe.capability_error`.
    pub(crate) fn report(&mut self) -> Value {
        if let Some((at, value)) = &self.last
            && at.elapsed() < REUSE
        {
            return value.clone();
        }
        let observed_at = storage::now().ok();
        let outcome = query(&self.program).and_then(|text| admitted(&text, self.variable));
        let (mut devices, error) = match outcome {
            Ok(rows) => (rows, None),
            Err(error) => (Vec::new(), Some(error)),
        };
        let capability_error = if devices.is_empty() {
            None
        } else {
            let reply = capability_query(&self.program)
                .and_then(|text| parse_capabilities(&text))
                .map_err(|error| format!("compute capability query: {error}"));
            join_capabilities(&mut devices, reply)
        };
        let value = json!({"devices":devices,"device_probe":{"source":"nvidia-smi",
            "ordinal_basis":"nvidia-smi index","observed_at":observed_at,
            "reuse_seconds":REUSE.as_secs(),"error":error,
            "capability_error":capability_error,"scope":SCOPE}});
        self.last = Some((Instant::now(), value.clone()));
        value
    }
}

/// Unit and host tests never start the system tool; they name a stand-in.
#[cfg(test)]
fn system_program() -> OsString {
    "metaclaw-test-build-has-no-device-program".into()
}
#[cfg(not(test))]
fn system_program() -> OsString {
    #[cfg(windows)]
    if let Some(root) = std::env::var_os("SystemRoot") {
        let path = PathBuf::from(root).join("System32").join("nvidia-smi.exe");
        if path.is_file() {
            return path.into_os_string();
        }
    }
    "nvidia-smi".into()
}

/// Chooses the bus order for an environment in which no device order is chosen.
///
/// `read` and `write` are the environment: this runtime's own in `pin_bus_order`, a stand-in
/// in tests. An absent or empty `CUDA_DEVICE_ORDER` becomes `PCI_BUS_ID`; any value that is
/// already there, the user's choice, is left as it is. Returns whether it wrote.
#[cfg(any(windows, test))]
fn establish_bus_order(read: fn(&str) -> Option<OsString>, write: fn(&str, &str)) -> bool {
    if read(DEVICE_ORDER).is_some_and(|order| !order.is_empty()) {
        return false;
    }
    write(DEVICE_ORDER, BUS_ORDER);
    true
}

/// Once for this process: the runtime's own environment, which every worker started
/// afterwards inherits. A test build never changes the environment of the test process.
#[cfg(all(windows, not(test)))]
fn pin_bus_order() {
    static PINNED: std::sync::Once = std::sync::Once::new();
    PINNED.call_once(|| {
        establish_bus_order(
            |name| std::env::var_os(name),
            // SAFETY: `std::env::set_var` is always safe to call on Windows, in a
            // multi-threaded program too, and this function is compiled for Windows only.
            // Both arguments are the constants above: no `=` or NUL in the name, no NUL in
            // the value, so the call cannot panic.
            |name, value| unsafe { std::env::set_var(name, value) },
        );
    });
}
/// Elsewhere the environment of a running multi-threaded program is not changed (it is not
/// safe to); a host with more than one GPU there still needs the variable set for the runtime.
#[cfg(not(all(windows, not(test))))]
fn pin_bus_order() {}

/// The memory rows of one reply, admitted only when their indices are CUDA ordinals in the
/// environment `variable` reads.
fn admitted(text: &str, variable: fn(&str) -> Option<OsString>) -> Result<Vec<Value>> {
    let rows = parse(text)?;
    ordinals_are_cuda_ordinals(rows.len(), variable)?;
    Ok(rows)
}

/// CUDA numbers devices fastest first unless told otherwise, and `CUDA_VISIBLE_DEVICES`
/// renumbers them; `nvidia-smi` numbers by bus. With one unfiltered device both agree.
fn ordinals_are_cuda_ordinals(count: usize, variable: fn(&str) -> Option<OsString>) -> Result<()> {
    let set = |name: &str| variable(name).filter(|value| !value.is_empty());
    if set("CUDA_VISIBLE_DEVICES").is_some() {
        return Err("CUDA_VISIBLE_DEVICES is set for this runtime, so nvidia-smi rows cannot be matched to CUDA device ordinals".into());
    }
    if count > 1 && set(DEVICE_ORDER).is_none_or(|order| order != BUS_ORDER) {
        return Err(format!(
            "{count} GPUs are present and CUDA_DEVICE_ORDER is not PCI_BUS_ID, so nvidia-smi rows cannot be matched to CUDA device ordinals"
        ));
    }
    Ok(())
}

/// The memory query. A failure status is `FAILURE` and nothing else, whatever the tool printed.
fn query(program: &OsString) -> Result<String> {
    let (success, text) = call(program, QUERY)?;
    if !success {
        return Err(FAILURE.into());
    }
    text
}

/// The capability query. When the tool ends with a failure status, the reason repeats the
/// first line it printed: an `nvidia-smi` older than the field answers
/// `Field "compute_cap" is not a valid field to query.` (standard output, exit 2), and
/// without that line the refusal reads like a broken tool.
fn capability_query(program: &OsString) -> Result<String> {
    let (success, text) = call(program, CAPABILITY_QUERY)?;
    if !success {
        return Err(refusal(text.as_deref().unwrap_or_default()));
    }
    text
}

/// `FAILURE`, followed by the first non-empty line of what the tool printed when there is one.
fn refusal(printed: &str) -> String {
    match printed.lines().map(str::trim).find(|line| !line.is_empty()) {
        Some(line) => format!("{FAILURE}: {}", shown(line)),
        None => FAILURE.into(),
    }
}

/// One bounded call. `Err` when it could not be started, did not end within the bound or could
/// not be waited for. Otherwise: whether it ended with a success status, and what it printed
/// (an `Err` when that could not be read within the output bound or is not UTF-8).
fn call(program: &OsString, arguments: [&str; 2]) -> Result<(bool, Result<String>)> {
    let mut command = Command::new(program);
    command
        .args(arguments)
        // The tool lists by bus whatever this says; stated so that the query never depends on it.
        .env(DEVICE_ORDER, BUS_ORDER)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    crate::filter_designer_service::process::remove_withheld(&mut command);
    let mut child = command
        .spawn()
        .map_err(|_| "nvidia-smi could not be started on this host")?;
    let stdout = child
        .stdout
        .take()
        .ok_or("nvidia-smi output is unavailable")?;
    let reader = thread::spawn(move || {
        let mut raw = Vec::new();
        let read = stdout.take(OUTPUT_MAX + 1).read_to_end(&mut raw);
        (read, raw)
    });
    let until = Instant::now() + PROBE_WALL;
    let outcome = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Ok(status.success()),
            Ok(None) if Instant::now() < until => thread::sleep(Duration::from_millis(5)),
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                break Err(format!(
                    "nvidia-smi did not answer within {} s",
                    PROBE_WALL.as_secs()
                ));
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                break Err(error.to_string());
            }
        }
    };
    let (read, raw) = reader
        .join()
        .map_err(|_| "nvidia-smi output reader failed")?;
    let success = outcome?;
    let text = if read.is_err() || raw.len() as u64 > OUTPUT_MAX {
        Err("nvidia-smi output could not be read within its bound".into())
    } else {
        String::from_utf8(raw).map_err(|_| "nvidia-smi output is not UTF-8".into())
    };
    Ok((success, text))
}

/// Rows of `index, name, memory.free, memory.total` with memory in whole MiB.
pub(super) fn parse(text: &str) -> Result<Vec<Value>> {
    let mut rows = Vec::new();
    let mut seen = BTreeSet::new();
    for line in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
        if rows.len() >= DEVICES_MAX {
            return Err("nvidia-smi listed more devices than the inventory bound".into());
        }
        let malformed = || format!("nvidia-smi row is malformed: {line:?}");
        // A product name may hold a comma; the index is first and the two sizes are last.
        let (index, rest) = line.split_once(',').ok_or_else(malformed)?;
        let mut tail = rest.rsplitn(3, ',');
        let total = tail.next().ok_or_else(malformed)?.trim();
        let free = tail.next().ok_or_else(malformed)?.trim();
        let name = tail.next().ok_or_else(malformed)?.trim();
        let ordinal: u32 = index.trim().parse().map_err(|_| malformed())?;
        let bytes = |mib: &str| {
            mib.parse::<u64>()
                .ok()
                .and_then(|n| n.checked_mul(MIB))
                .ok_or_else(malformed)
        };
        let (free, total) = (bytes(free)?, bytes(total)?);
        if name.is_empty()
            || name.len() > 256
            || name.chars().any(char::is_control)
            || total == 0
            || free > total
            || !seen.insert(ordinal)
        {
            return Err(malformed());
        }
        rows.push(json!({"ordinal":ordinal,"name":name,"free_bytes":free,"total_bytes":total}));
    }
    if rows.is_empty() {
        return Err("nvidia-smi listed no device".into());
    }
    Ok(rows)
}

/// Lines of `index, compute_cap` as the tool's own text by index. A line that names no index,
/// an index named twice, no line at all or more lines than the bound refuses the whole reply;
/// whether a value is a capability is decided for each row in `join_capabilities`.
fn parse_capabilities(text: &str) -> Result<BTreeMap<u32, String>> {
    let mut values = BTreeMap::new();
    for line in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
        if values.len() >= DEVICES_MAX {
            return Err("nvidia-smi listed more devices than the inventory bound".into());
        }
        let malformed = || format!("nvidia-smi row is malformed: {}", shown(line));
        let (index, value) = line.split_once(',').ok_or_else(malformed)?;
        let ordinal: u32 = index.trim().parse().map_err(|_| malformed())?;
        if values.insert(ordinal, value.trim().to_owned()).is_some() {
            return Err(malformed());
        }
    }
    if values.is_empty() {
        return Err("nvidia-smi listed no device".into());
    }
    Ok(values)
}

/// `<major>.<minor>` as two unsigned integers in plain decimal digits, without a sign, a
/// space or a leading zero (`8.10` is minor ten; `8.06` is refused, it is not minor six).
/// Anything else is not a capability.
fn capability(text: &str) -> Option<&str> {
    let number = |part: &str| {
        (1..=4).contains(&part.len())
            && part.bytes().all(|byte| byte.is_ascii_digit())
            && (part.len() == 1 || !part.starts_with('0'))
    };
    let (major, minor) = text.split_once('.')?;
    (number(major) && number(minor)).then_some(text)
}

/// Joins the capability reply to the memory rows by index. Every row gains
/// `compute_capability`; one that is not known is `null` with `compute_capability_error`.
/// A capability line for an index without a memory row makes no row. Returns the failure of
/// the call itself, which is then every row's reason.
fn join_capabilities(rows: &mut [Value], reply: Result<BTreeMap<u32, String>>) -> Option<String> {
    for row in rows.iter_mut() {
        let ordinal = row["ordinal"]
            .as_u64()
            .and_then(|ordinal| u32::try_from(ordinal).ok());
        let found = match (&reply, ordinal) {
            (Err(error), _) => Err(error.clone()),
            (Ok(_), None) => Err("the device row has no index to join a capability to".into()),
            (Ok(values), Some(ordinal)) => match values.get(&ordinal) {
                None => Err(format!(
                    "nvidia-smi listed no compute capability for device {ordinal}"
                )),
                Some(value) => capability(value).map(str::to_owned).ok_or_else(|| {
                    format!(
                        "nvidia-smi gave {} as the compute capability of device {ordinal}, which is not <major>.<minor>",
                        shown(value)
                    )
                }),
            },
        };
        let Some(row) = row.as_object_mut() else {
            continue;
        };
        match found {
            Ok(value) => {
                row.insert("compute_capability".into(), value.into());
            }
            Err(reason) => {
                row.insert("compute_capability".into(), Value::Null);
                row.insert("compute_capability_error".into(), reason.into());
            }
        }
    }
    reply.err()
}

/// A piece of the tool's reply inside a reason: quoted, escaped and bounded.
fn shown(text: &str) -> String {
    let cut: String = text.chars().take(SHOWN_MAX).collect();
    format!("{cut:?}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_become_planner_inventory_in_bytes() {
        let rows =
            parse("0, NVIDIA GeForce RTX 5090, 31459, 32607\r\n1, Vendor, Model X, 0, 8192\n")
                .unwrap();
        assert_eq!(
            rows,
            vec![
                json!({"ordinal":0,"name":"NVIDIA GeForce RTX 5090","free_bytes":31459u64<<20,"total_bytes":32607u64<<20}),
                json!({"ordinal":1,"name":"Vendor, Model X","free_bytes":0,"total_bytes":8192u64<<20}),
            ]
        );
    }

    #[test]
    fn malformed_or_inconsistent_rows_are_refused_whole() {
        for text in [
            "",
            "\n",
            "0, GPU, 10",
            "x, GPU, 1, 2",
            "0, GPU, 3, 2",
            "0, GPU, 1, 0",
            "0, GPU, [N/A], 2",
            "0, GPU, -1, 2",
            "0, , 1, 2",
            "0, GPU, 1, 2\n0, GPU, 1, 2",
            "0, GPU, 1, 17592186044416",
            "0, G\u{7}PU, 1, 2",
        ] {
            assert!(parse(text).is_err(), "{text:?}");
        }
        let many = (0..=DEVICES_MAX)
            .map(|i| format!("{i}, GPU, 1, 2\n"))
            .collect::<String>();
        assert!(parse(&many).unwrap_err().contains("bound"));
    }

    #[test]
    fn rows_are_refused_when_they_cannot_be_matched_to_cuda_ordinals() {
        let none: fn(&str) -> Option<OsString> = |_| None;
        assert!(ordinals_are_cuda_ordinals(1, none).is_ok());
        assert!(
            ordinals_are_cuda_ordinals(2, none)
                .unwrap_err()
                .contains("CUDA_DEVICE_ORDER is not PCI_BUS_ID")
        );
        let by_bus: fn(&str) -> Option<OsString> =
            |name| (name == "CUDA_DEVICE_ORDER").then(|| "PCI_BUS_ID".into());
        assert!(ordinals_are_cuda_ordinals(2, by_bus).is_ok());
        let filtered: fn(&str) -> Option<OsString> =
            |name| (name == "CUDA_VISIBLE_DEVICES").then(|| "1".into());
        assert!(
            ordinals_are_cuda_ordinals(1, filtered)
                .unwrap_err()
                .contains("CUDA_VISIBLE_DEVICES is set")
        );
        let empty: fn(&str) -> Option<OsString> =
            |name| (name == "CUDA_VISIBLE_DEVICES").then(OsString::new);
        assert!(ordinals_are_cuda_ordinals(1, empty).is_ok());
    }

    // A stand-in for the environment of the runtime process, one per test thread.
    thread_local! {
        static PARENT: std::cell::RefCell<BTreeMap<String, OsString>> =
            const { std::cell::RefCell::new(BTreeMap::new()) };
    }
    fn parent(name: &str) -> Option<OsString> {
        PARENT.with(|variables| variables.borrow().get(name).cloned())
    }
    fn set_parent(name: &str, value: &str) {
        PARENT.with(|variables| {
            variables.borrow_mut().insert(name.to_owned(), value.into());
        });
    }

    #[test]
    fn two_gpus_are_admitted_without_a_device_order_set_in_the_parent_process() {
        let two = "0, NVIDIA GeForce RTX 5090, 31459, 32607\n1, NVIDIA RTX A6000, 48000, 49140\n";
        // The parent process sets neither variable: before HARP-040 this host got no rows.
        assert_eq!(parent(DEVICE_ORDER), None);
        assert_eq!(parent("CUDA_VISIBLE_DEVICES"), None);
        assert!(
            admitted(two, parent)
                .unwrap_err()
                .contains("2 GPUs are present and CUDA_DEVICE_ORDER is not PCI_BUS_ID")
        );
        // The runtime chooses the bus order in its own environment, once.
        assert!(establish_bus_order(parent, set_parent));
        assert_eq!(parent(DEVICE_ORDER), Some(OsString::from("PCI_BUS_ID")));
        assert!(!establish_bus_order(parent, set_parent));
        // Both rows are admitted, with the indices of the tool as CUDA ordinals.
        let rows = admitted(two, parent).unwrap();
        assert_eq!(
            rows,
            vec![
                json!({"ordinal":0,"name":"NVIDIA GeForce RTX 5090","free_bytes":31459u64<<20,"total_bytes":32607u64<<20}),
                json!({"ordinal":1,"name":"NVIDIA RTX A6000","free_bytes":48000u64<<20,"total_bytes":49140u64<<20}),
            ]
        );
        // One GPU needed no order before and needs none now.
        assert_eq!(admitted("0, GPU, 1, 2\n", |_| None).unwrap().len(), 1);
    }

    #[test]
    fn an_empty_device_order_is_replaced_and_a_chosen_one_is_kept() {
        let two = "0, A, 1, 2\n1, B, 3, 4\n";
        set_parent(DEVICE_ORDER, "");
        assert!(establish_bus_order(parent, set_parent));
        assert_eq!(admitted(two, parent).unwrap().len(), 2);
        // The user's own order is never replaced, and the rows are then refused with the reason.
        set_parent(DEVICE_ORDER, "FASTEST_FIRST");
        assert!(!establish_bus_order(parent, set_parent));
        assert_eq!(parent(DEVICE_ORDER), Some(OsString::from("FASTEST_FIRST")));
        assert!(
            admitted(two, parent)
                .unwrap_err()
                .contains("CUDA_DEVICE_ORDER is not PCI_BUS_ID")
        );
        // A device filter renumbers devices under any order: still refused.
        set_parent(DEVICE_ORDER, "PCI_BUS_ID");
        set_parent("CUDA_VISIBLE_DEVICES", "1");
        assert!(!establish_bus_order(parent, set_parent));
        assert!(
            admitted(two, parent)
                .unwrap_err()
                .contains("CUDA_VISIBLE_DEVICES is set")
        );
    }

    #[test]
    fn a_stand_in_probe_and_a_test_build_leave_the_process_environment_alone() {
        // `Probe::new` in a test build writes nothing: the test process keeps its environment.
        let before = std::env::var_os(DEVICE_ORDER);
        let _probe = Probe::new();
        assert_eq!(std::env::var_os(DEVICE_ORDER), before);
        // The stand-in constructors read their own fixed environments, as the host tests rely on.
        let plain = Probe::with_program(PathBuf::from("absent"));
        assert_eq!((plain.variable)(DEVICE_ORDER), None);
        let by_bus = Probe::with_program(PathBuf::from("absent")).ordered_by_bus();
        assert_eq!(
            (by_bus.variable)(DEVICE_ORDER),
            Some(OsString::from("PCI_BUS_ID"))
        );
        assert!(ordinals_are_cuda_ordinals(2, plain.variable).is_err());
        assert!(ordinals_are_cuda_ordinals(2, by_bus.variable).is_ok());
    }

    #[test]
    fn one_reply_is_reused_for_a_burst_of_requests() {
        let mut probe = Probe::new();
        let first = probe.report();
        assert_eq!(first["devices"], json!([]));
        assert!(
            first["device_probe"]["error"]
                .as_str()
                .unwrap()
                .contains("could not be started")
        );
        // A second query would be observed at a later instant and replace `last`.
        let stored = probe.last.as_ref().unwrap().0;
        assert_eq!(probe.report(), first);
        assert_eq!(probe.last.as_ref().unwrap().0, stored);
    }

    #[test]
    fn the_two_queries_are_separate_and_the_memory_query_is_unchanged() {
        assert_eq!(
            QUERY,
            [
                "--query-gpu=index,name,memory.free,memory.total",
                "--format=csv,noheader,nounits"
            ]
        );
        assert_eq!(
            CAPABILITY_QUERY,
            [
                "--query-gpu=index,compute_cap",
                "--format=csv,noheader,nounits"
            ]
        );
        assert!(QUERY.iter().all(|argument| !argument.contains("compute")));
    }

    #[test]
    fn a_refusal_repeats_the_first_printed_line_and_a_silent_failure_stays_plain() {
        // What this host's nvidia-smi prints for a field it does not know (CRLF, a blank line).
        assert_eq!(
            refusal("Field \"compute_cap\" is not a valid field to query.\r\n\r\n"),
            "nvidia-smi reported a failure: \"Field \\\"compute_cap\\\" is not a valid field to query.\""
        );
        // Only the first non-empty line, trimmed.
        assert_eq!(
            refusal("\r\n  \n\tNVIDIA-SMI has failed.  \nMake sure the driver runs.\n0, 12.0\n"),
            "nvidia-smi reported a failure: \"NVIDIA-SMI has failed.\""
        );
        // A tool that printed nothing gives the fixed reason and no empty quotation.
        for printed in ["", "\n", " \r\n\t\r\n"] {
            assert_eq!(refusal(printed), FAILURE, "{printed:?}");
        }
        assert_eq!(FAILURE, "nvidia-smi reported a failure");
        // The repeated piece is bounded and escaped.
        let reason = refusal(&format!("a\u{7}\u{1b}[31m{}\n", "y".repeat(4096)));
        assert!(
            reason.len() < 128 && !reason.contains(['\u{7}', '\u{1b}']),
            "{reason}"
        );
        assert!(reason.starts_with("nvidia-smi reported a failure: \"a\\u{7}\\u{1b}[31myyy"));
    }

    #[test]
    fn a_capability_is_two_plain_unsigned_integers_and_nothing_else() {
        for text in ["12.0", "8.6", "8.10", "7.5", "0.0", "10.12", "9999.9999"] {
            assert_eq!(capability(text), Some(text), "{text:?}");
        }
        for text in [
            "",
            "[N/A]",
            "N/A",
            "12",
            "12.",
            ".0",
            ".",
            "8.6.1",
            "8,6",
            "+8.6",
            "-8.6",
            "8.-6",
            "8.+6",
            " 8.6",
            "8.6 ",
            "8. 6",
            "08.6",
            "8.06",
            "00.0",
            "1e1.0",
            "0x8.6",
            "8.6f",
            "12345.0",
            "8.12345",
            "\u{668}.\u{666}",
            "sm_86",
        ] {
            assert_eq!(capability(text), None, "{text:?}");
        }
    }

    #[test]
    fn a_capability_reply_is_read_by_index_or_refused_whole() {
        assert_eq!(
            parse_capabilities("0, 12.0\r\n3, [N/A]\n\n1,8.6\n").unwrap(),
            BTreeMap::from([
                (0, "12.0".to_owned()),
                (1, "8.6".to_owned()),
                (3, "[N/A]".to_owned())
            ])
        );
        // A value is not judged here: an empty one is kept for its row's reason.
        assert_eq!(
            parse_capabilities("0,").unwrap(),
            BTreeMap::from([(0, String::new())])
        );
        for (text, reason) in [
            ("", "no device"),
            ("\n \n", "no device"),
            ("12.0", "malformed"),
            ("x, 12.0", "malformed"),
            ("-1, 12.0", "malformed"),
            ("0, 12.0\n0, 8.6", "malformed"),
        ] {
            assert!(
                parse_capabilities(text).unwrap_err().contains(reason),
                "{text:?}"
            );
        }
        let many = (0..=DEVICES_MAX)
            .map(|i| format!("{i}, 8.6\n"))
            .collect::<String>();
        assert!(parse_capabilities(&many).unwrap_err().contains("bound"));
        // A reason repeats a bounded, escaped piece of the reply.
        let long = format!("{}\u{7}", "y".repeat(4096));
        let reason = parse_capabilities(&long).unwrap_err();
        assert!(reason.len() < 128 && !reason.contains('\u{7}'), "{reason}");
    }

    #[test]
    fn capabilities_join_the_memory_rows_by_index_and_never_remove_one() {
        let memory = || parse("0, A, 1, 2\n1, B, 3, 4\n2, C, 5, 6\n4, D, 7, 8\n").unwrap();
        let mut rows = memory();
        let reply = parse_capabilities("1, 8.6\n2, [N/A]\n4, 12\n7, 9.0\n");
        assert_eq!(join_capabilities(&mut rows, reply), None);
        assert_eq!(
            rows[1],
            json!({"ordinal":1,"name":"B","free_bytes":3u64<<20,"total_bytes":4u64<<20,
                "compute_capability":"8.6"})
        );
        for (row, reason) in [
            (0, "nvidia-smi listed no compute capability for device 0"),
            (
                2,
                "nvidia-smi gave \"[N/A]\" as the compute capability of device 2, which is not <major>.<minor>",
            ),
            (
                3,
                "nvidia-smi gave \"12\" as the compute capability of device 4, which is not <major>.<minor>",
            ),
        ] {
            assert_eq!(rows[row]["compute_capability"], Value::Null);
            assert_eq!(rows[row]["compute_capability_error"], reason);
        }
        // The four memory values of every row are as the memory query gave them.
        for (joined, plain) in rows.iter().zip(memory()) {
            for key in ["ordinal", "name", "free_bytes", "total_bytes"] {
                assert_eq!(joined[key], plain[key]);
            }
        }
        assert_eq!(rows.len(), 4);
        // A failed call is every row's reason and the returned failure; no row leaves.
        let mut rows = memory();
        let failure = "compute capability query: nvidia-smi reported a failure";
        assert_eq!(
            join_capabilities(&mut rows, Err(failure.into())).as_deref(),
            Some(failure)
        );
        assert_eq!(rows.len(), 4);
        for row in &rows {
            assert_eq!(row["compute_capability"], Value::Null);
            assert_eq!(row["compute_capability_error"], failure);
        }
    }
}
