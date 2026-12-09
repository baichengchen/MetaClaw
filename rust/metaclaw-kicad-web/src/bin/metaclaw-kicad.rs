//! `metaclaw-kicad <subcommand> ...`: native checks on KiCad files with the same code the browser runs.
//!
//! Exit codes: 0 success, 1 the check failed (parse error, bytes differ, a refused step, ...), 2 usage error.
//! To add a subcommand, write `fn name(args: &[String]) -> Outcome` and add one row to `SUBCOMMANDS`.
//! The project subcommands (`project`, `manifest`, `export-zip`, `apply`) need the `project` feature;
//! `export-altium` needs `altium`.

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use metaclaw_kicad::parse_bytes;
use metaclaw_kicad_web::{ApiError, roundtrip, stats_of};

/// A subcommand's result: `Ok` succeeds, `Fail` is a failed check (exit 1), `Usage` a bad invocation (exit 2).
enum Outcome {
    Ok,
    Fail(String),
    Usage(String),
}

struct Subcommand {
    name: &'static str,
    usage: &'static str,
    summary: &'static str,
    run: fn(&[String]) -> Outcome,
}

const SUBCOMMANDS: &[Subcommand] = &[
    Subcommand {
        name: "roundtrip",
        usage: "roundtrip <file>... [--expand]",
        summary: "parse, print and compare the bytes (--expand prints every list from its nodes)",
        run: cmd_roundtrip,
    },
    Subcommand {
        name: "stats",
        usage: "stats <file> [--json]",
        summary: "counts of the root's children by head",
        run: cmd_stats,
    },
    #[cfg(feature = "project")]
    Subcommand {
        name: "project",
        usage: "project <folder|zip> [--json]",
        summary: "the projects of a workspace: sheets, board, missing references, the lean file set",
        run: project_cli::cmd_project,
    },
    #[cfg(feature = "project")]
    Subcommand {
        name: "manifest",
        usage: "manifest <folder> --id <id> --title <t> [--description <d>] --project <id>=<label>=<name>... [--out <file>]",
        summary: "write the schema metahz.kicad-example/2 manifest of the lean file sets",
        run: project_cli::cmd_manifest,
    },
    #[cfg(feature = "project")]
    Subcommand {
        name: "export-zip",
        usage: "export-zip <folder|zip> --project <name> --out <zip> [--all] [--time YYYY-MM-DDTHH:MM:SS]",
        summary: "the project's lean file set (--all: every file of the project) as a zip, as the browser exports it",
        run: project_cli::cmd_export_zip,
    },
    #[cfg(feature = "project")]
    Subcommand {
        name: "apply",
        usage: "apply <folder|zip> --project <name> --commands <json> --out <folder> [--allow-refusals] [--json]",
        summary: "replay a step list on the project session and write its lean file set (the browser's referee twin)",
        run: project_cli::cmd_apply,
    },
    #[cfg(feature = "sch")]
    Subcommand {
        name: "netlist",
        usage: "netlist <folder|zip> --project <name> [--out <file>] [--source <s>] [--date <d>]",
        summary: "the project's KiCad netlist (kicadsexpr) as the browser's sch.netlist() writes it",
        run: project_cli::cmd_netlist,
    },
    #[cfg(feature = "sch")]
    Subcommand {
        name: "draw-sheet",
        usage: "draw-sheet <folder|zip> --project <name> (--sheet <path> [--out <file>] | --all --out <folder>)",
        summary: "the drawing of a sheet instance as sch.drawing() answers it (--all: every instance and index.json)",
        run: project_cli::cmd_draw_sheet,
    },
    #[cfg(feature = "altium")]
    Subcommand {
        name: "export-altium",
        usage: "export-altium <folder|zip> --project <name> --out <folder> [--seed N] [--zip <file>] [--time YYYY-MM-DDTHH:MM:SS]",
        summary: "the project's Altium project (.PrjPcb, .SchDoc per sheet instance, .PcbDoc) and <name>.notes.json, as the browser's exportAltium makes it (--zip: also its archive)",
        run: project_cli::cmd_export_altium,
    },
    #[cfg(feature = "pcb")]
    Subcommand {
        name: "render-stats",
        usage: "render-stats <board.kicad_pcb> [--json] [--editor]",
        summary: "the board's render slots as the browser builds them: counts, bytes, times per step and per zone layer",
        run: board_cli::cmd_render_stats,
    },
    #[cfg(feature = "pcb")]
    Subcommand {
        name: "dump-slots",
        usage: "dump-slots <board.kicad_pcb> --out <folder> [--fills]",
        summary: "write the board's summary, render slots (as layers()/drills()/outline() deliver them) and scene3d as files",
        run: board_cli::cmd_dump_slots,
    },
];

fn read(path: &str) -> Result<Vec<u8>, Outcome> {
    std::fs::read(Path::new(path)).map_err(|e| Outcome::Fail(format!("cannot read {path}: {e}")))
}

fn split_flags(args: &[String]) -> (Vec<&str>, Vec<&str>) {
    let mut files = Vec::new();
    let mut flags = Vec::new();
    for a in args {
        if a.starts_with("--") {
            flags.push(a.as_str());
        } else {
            files.push(a.as_str());
        }
    }
    (files, flags)
}

fn parse_failure(e: &ApiError) -> Outcome {
    Outcome::Fail(e.to_string())
}

fn cmd_roundtrip(args: &[String]) -> Outcome {
    let (files, flags) = split_flags(args);
    if let Some(f) = flags.iter().find(|f| **f != "--expand") {
        return Outcome::Usage(format!("unknown option {f}"));
    }
    if files.is_empty() {
        return Outcome::Usage("roundtrip needs at least one file".into());
    }
    let expand = flags.contains(&"--expand");
    let mut failed = 0usize;
    for file in &files {
        let bytes = match read(file) {
            Ok(b) => b,
            Err(o) => return o,
        };
        let started = Instant::now();
        match roundtrip(file, &bytes, expand) {
            Ok(r) if r.identical => println!(
                "OK {file}: {} bytes identical{} ({:.1} ms)",
                r.bytes,
                if expand { ", printed from nodes" } else { "" },
                started.elapsed().as_secs_f64() * 1e3
            ),
            Ok(r) => {
                failed += 1;
                println!(
                    "DIFFERS {file}: {} bytes in, {} out, first difference at byte {}",
                    r.bytes,
                    r.printed_bytes,
                    r.first_difference.unwrap_or(0)
                );
            }
            Err(e) => {
                failed += 1;
                println!("FAILED {e}");
            }
        }
    }
    if failed == 0 {
        Outcome::Ok
    } else {
        Outcome::Fail(format!("{failed} of {} files failed", files.len()))
    }
}

fn cmd_stats(args: &[String]) -> Outcome {
    let (files, flags) = split_flags(args);
    if let Some(f) = flags.iter().find(|f| **f != "--json") {
        return Outcome::Usage(format!("unknown option {f}"));
    }
    let [file] = files.as_slice() else {
        return Outcome::Usage("stats needs exactly one file".into());
    };
    let bytes = match read(file) {
        Ok(b) => b,
        Err(o) => return o,
    };
    let doc = match parse_bytes(&bytes) {
        Ok(d) => d,
        Err(e) => return parse_failure(&ApiError::parse(file, &e)),
    };
    let s = stats_of(file, &doc);
    if flags.contains(&"--json") {
        match serde_json::to_string_pretty(&s) {
            Ok(t) => println!("{t}"),
            Err(e) => return Outcome::Fail(e.to_string()),
        }
    } else {
        println!("{file}: ({} ...), {} bytes", s.root_head, s.bytes);
        for (head, n) in &s.top_level {
            println!("{n:>8}  {head}");
        }
        println!("{:>8}  (atoms)", s.top_level_atoms);
    }
    Outcome::Ok
}

/// The project subcommands: thin readers and writers around `metaclaw_kicad_web::project`, the code the
/// browser's `KicadFiles` / `KicadProject` run.
#[cfg(feature = "project")]
mod project_cli {
    use std::path::Path;
    use std::time::{SystemTime, UNIX_EPOCH};

    use metaclaw_kicad_project::{WorkspaceInfo, ZipTime, fs as wfs};
    use metaclaw_kicad_web::project::{FileSet, ProjectSession, file_set_limits};
    use serde_json::Value;

    use super::Outcome;

    /// Folders never read from a workspace folder.
    const SKIP_FOLDERS: &[&str] = &[".git", "__pycache__", "node_modules"];

    /// Options `--name value` (repeatable) and bare flags, after one positional input.
    struct Args {
        input: Option<String>,
        values: Vec<(String, String)>,
        flags: Vec<String>,
    }

    fn parse_args(args: &[String], with_value: &[&str], bare: &[&str]) -> Result<Args, Outcome> {
        let mut out = Args {
            input: None,
            values: Vec::new(),
            flags: Vec::new(),
        };
        let mut i = 0;
        while i < args.len() {
            let a = &args[i];
            if with_value.contains(&a.as_str()) {
                let Some(v) = args.get(i + 1) else {
                    return Err(Outcome::Usage(format!("{a} needs a value")));
                };
                out.values.push((a.clone(), v.clone()));
                i += 2;
            } else if bare.contains(&a.as_str()) {
                out.flags.push(a.clone());
                i += 1;
            } else if a.starts_with("--") {
                return Err(Outcome::Usage(format!("unknown option {a}")));
            } else if out.input.is_none() {
                out.input = Some(a.clone());
                i += 1;
            } else {
                return Err(Outcome::Usage(format!("unexpected argument {a}")));
            }
        }
        Ok(out)
    }

    impl Args {
        fn one(&self, name: &str) -> Option<&str> {
            self.values
                .iter()
                .rev()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.as_str())
        }

        fn all(&self, name: &str) -> Vec<&str> {
            self.values
                .iter()
                .filter(|(k, _)| k == name)
                .map(|(_, v)| v.as_str())
                .collect()
        }

        fn has(&self, flag: &str) -> bool {
            self.flags.iter().any(|f| f == flag)
        }

        fn need(&self, name: &str) -> Result<&str, Outcome> {
            self.one(name)
                .ok_or_else(|| Outcome::Usage(format!("{name} is required")))
        }

        fn input(&self) -> Result<&str, Outcome> {
            self.input
                .as_deref()
                .ok_or_else(|| Outcome::Usage("a workspace folder or zip is required".into()))
        }
    }

    fn fail(e: impl std::fmt::Display) -> Outcome {
        Outcome::Fail(e.to_string())
    }

    /// A file set from a folder (every file below it, paths relative to it) or from a zip archive, with the
    /// browser's limits.
    fn load(input: &str) -> Result<FileSet, Outcome> {
        let path = Path::new(input);
        let set = FileSet::new();
        if path.is_dir() {
            let entries = wfs::read_folder(path, SKIP_FOLDERS, &file_set_limits())
                .map_err(|e| Outcome::Fail(format!("cannot read {input}: {e}")))?;
            for (p, b) in entries {
                set.put(&p, b).map_err(fail)?;
            }
        } else {
            let bytes = std::fs::read(path)
                .map_err(|e| Outcome::Fail(format!("cannot read {input}: {e}")))?;
            set.import_zip(&bytes).map_err(fail)?;
        }
        Ok(set)
    }

    fn write_out(out: &str, bytes: &[u8]) -> Result<(), Outcome> {
        if let Some(dir) = Path::new(out).parent()
            && !dir.as_os_str().is_empty()
        {
            std::fs::create_dir_all(dir).map_err(|e| Outcome::Fail(format!("{out}: {e}")))?;
        }
        std::fs::write(out, bytes).map_err(|e| Outcome::Fail(format!("{out}: {e}")))
    }

    pub fn cmd_project(args: &[String]) -> Outcome {
        let a = match parse_args(args, &[], &["--json"]) {
            Ok(a) => a,
            Err(o) => return o,
        };
        let input = match a.input() {
            Ok(i) => i,
            Err(o) => return o,
        };
        let set = match load(input) {
            Ok(s) => s,
            Err(o) => return o,
        };
        let projects = match set.projects() {
            Ok(p) => p,
            Err(e) => return fail(e),
        };
        if a.has("--json") {
            match serde_json::to_string_pretty(&projects) {
                Ok(t) => println!("{t}"),
                Err(e) => return fail(e),
            }
        } else {
            for p in &projects {
                let bytes: u64 = p.files.iter().map(|f| f.bytes).sum();
                println!(
                    "{} ({}): {} sheet files, {} instances, board {}, {} missing, lean set {} files {} bytes",
                    p.name,
                    if p.folder.is_empty() { "." } else { &p.folder },
                    p.sheets.len(),
                    p.sheets.iter().map(|s| s.instances).sum::<usize>(),
                    p.board.as_deref().unwrap_or("none"),
                    p.missing.len(),
                    p.files.len(),
                    bytes
                );
                for m in &p.missing {
                    println!(
                        "  missing {} {} in {} ({})",
                        m.kind, m.target, m.from, m.reason
                    );
                }
            }
        }
        Outcome::Ok
    }

    pub fn cmd_manifest(args: &[String]) -> Outcome {
        let a = match parse_args(
            args,
            &["--id", "--title", "--description", "--project", "--out"],
            &[],
        ) {
            Ok(a) => a,
            Err(o) => return o,
        };
        let (input, id, title) = match (a.input(), a.need("--id"), a.need("--title")) {
            (Ok(i), Ok(id), Ok(t)) => (i, id, t),
            (Err(o), _, _) | (_, Err(o), _) | (_, _, Err(o)) => return o,
        };
        let mut projects = Vec::new();
        for p in a.all("--project") {
            let parts: Vec<&str> = p.splitn(3, '=').collect();
            let [pid, label, name] = parts.as_slice() else {
                return Outcome::Usage(format!("--project {p}: write <id>=<label>=<name>"));
            };
            projects.push((pid.to_string(), label.to_string(), name.to_string()));
        }
        if projects.is_empty() {
            return Outcome::Usage("at least one --project is required".into());
        }
        let set = match load(input) {
            Ok(s) => s,
            Err(o) => return o,
        };
        let info = WorkspaceInfo {
            id: id.to_string(),
            title: title.to_string(),
            description: a.one("--description").unwrap_or("").to_string(),
        };
        let text = match set.manifest_json(&info, &projects) {
            Ok(t) => t,
            Err(e) => return fail(e),
        };
        match a.one("--out") {
            Some(out) => match write_out(out, text.as_bytes()) {
                Ok(()) => {
                    println!("wrote {out} ({} bytes)", text.len());
                    Outcome::Ok
                }
                Err(o) => o,
            },
            None => {
                print!("{text}");
                Outcome::Ok
            }
        }
    }

    /// Days since 1970-01-01 to (year, month, day) in the proleptic Gregorian calendar.
    fn civil(days: i64) -> (i64, u32, u32) {
        let z = days + 719_468;
        let era = z.div_euclid(146_097);
        let doe = z.rem_euclid(146_097);
        let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
        let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
        (yoe + era * 400 + i64::from(m <= 2), m, d)
    }

    /// `YYYY-MM-DDTHH:MM:SS` (UTC), or the real clock in UTC when absent.
    fn zip_time(text: Option<&str>) -> Result<ZipTime, Outcome> {
        match text {
            Some(t) => {
                let n: Vec<u32> = t
                    .split(['-', 'T', ':'])
                    .map(str::parse)
                    .collect::<Result<_, _>>()
                    .map_err(|_| {
                        Outcome::Usage(format!("--time {t}: write YYYY-MM-DDTHH:MM:SS"))
                    })?;
                let [y, mo, d, h, mi, s] = n.as_slice() else {
                    return Err(Outcome::Usage(format!(
                        "--time {t}: write YYYY-MM-DDTHH:MM:SS"
                    )));
                };
                // A number that does not fit its field is refused here, never wrapped into another time
                // (`--time 2026-300-01T...` used to become month 44); the zip writer checks the calendar.
                let field = |v: u32| {
                    u8::try_from(v).map_err(|_| {
                        Outcome::Usage(format!("--time {t}: write YYYY-MM-DDTHH:MM:SS"))
                    })
                };
                Ok(ZipTime {
                    year: u16::try_from(*y).map_err(|_| {
                        Outcome::Usage(format!("--time {t}: write YYYY-MM-DDTHH:MM:SS"))
                    })?,
                    month: field(*mo)?,
                    day: field(*d)?,
                    hour: field(*h)?,
                    minute: field(*mi)?,
                    second: field(*s)?,
                })
            }
            None => {
                let secs = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs() as i64)
                    .unwrap_or(0);
                let (y, m, d) = civil(secs.div_euclid(86_400));
                let rem = secs.rem_euclid(86_400);
                Ok(ZipTime {
                    year: y as u16,
                    month: m as u8,
                    day: d as u8,
                    hour: (rem / 3600) as u8,
                    minute: (rem % 3600 / 60) as u8,
                    second: (rem % 60) as u8,
                })
            }
        }
    }

    pub fn cmd_export_zip(args: &[String]) -> Outcome {
        let a = match parse_args(args, &["--project", "--out", "--time"], &["--all"]) {
            Ok(a) => a,
            Err(o) => return o,
        };
        let (input, name, out) = match (a.input(), a.need("--project"), a.need("--out")) {
            (Ok(i), Ok(n), Ok(o)) => (i, n, o),
            (Err(o), _, _) | (_, Err(o), _) | (_, _, Err(o)) => return o,
        };
        let time = match zip_time(a.one("--time")) {
            Ok(t) => t,
            Err(o) => return o,
        };
        let set = match load(input) {
            Ok(s) => s,
            Err(o) => return o,
        };
        let zip = match set.export_zip(name, !a.has("--all"), time) {
            Ok(z) => z,
            Err(e) => return fail(e),
        };
        match write_out(out, &zip) {
            Ok(()) => {
                println!("wrote {out} ({} bytes)", zip.len());
                Outcome::Ok
            }
            Err(o) => o,
        }
    }

    /// The seed of the native exporter's default (`kicad_project_to_altium` without `--seed`).
    #[cfg(feature = "altium")]
    const ALTIUM_DEFAULT_SEED: u64 = 20_261_115;

    #[cfg(feature = "altium")]
    pub fn cmd_export_altium(args: &[String]) -> Outcome {
        use std::time::Instant;
        let a = match parse_args(
            args,
            &["--project", "--out", "--seed", "--zip", "--time"],
            &[],
        ) {
            Ok(a) => a,
            Err(o) => return o,
        };
        let (input, name, out) = match (a.input(), a.need("--project"), a.need("--out")) {
            (Ok(i), Ok(n), Ok(o)) => (i, n, o),
            (Err(o), _, _) | (_, Err(o), _) | (_, _, Err(o)) => return o,
        };
        let seed = match a.one("--seed").map(str::parse::<u64>).transpose() {
            Ok(s) => s.unwrap_or(ALTIUM_DEFAULT_SEED),
            Err(_) => return Outcome::Usage("--seed takes a whole number".into()),
        };
        let time = match zip_time(a.one("--time")) {
            Ok(t) => t,
            Err(o) => return o,
        };
        let set = match load(input) {
            Ok(s) => s,
            Err(o) => return o,
        };
        let started = Instant::now();
        let made = match set.altium_files(name, seed) {
            Ok(m) => m,
            Err(e) => return fail(e),
        };
        let export_s = started.elapsed().as_secs_f64();
        let dir = Path::new(out);
        if let Err(e) = std::fs::create_dir_all(dir) {
            return Outcome::Fail(format!("{out}: {e}"));
        }
        for (path, bytes) in &made.files {
            if let Err(o) = write_out(&dir.join(path).to_string_lossy(), bytes) {
                return o;
            }
            println!("{path} {} bytes", bytes.len());
        }
        let notes = match serde_json::to_string_pretty(&made.notes) {
            Ok(t) => t,
            Err(e) => return fail(e),
        };
        if let Err(o) = write_out(
            &dir.join(format!("{name}.notes.json")).to_string_lossy(),
            notes.as_bytes(),
        ) {
            return o;
        }
        if let Some(zip_out) = a.one("--zip") {
            let zipped = match metaclaw_kicad_web::altium::zip_export(&made, time) {
                Ok(z) => z,
                Err(e) => return fail(e),
            };
            if let Err(o) = write_out(zip_out, &zipped.zip) {
                return o;
            }
            println!("wrote {zip_out} ({} bytes)", zipped.zip.len());
        }
        let c = &made.counts;
        println!(
            "{name}: {} files, {} sheets, {} schematic components, {} board components, {} nets, linked {}, unlinked {}, {} notes; seed {seed}; export {export_s:.2} s",
            made.files.len(),
            c.sheets,
            c.schematic_components,
            c.board_components,
            c.nets,
            c.linked,
            c.unlinked,
            made.notes.len()
        );
        Outcome::Ok
    }

    fn to_value<T: serde::Serialize>(
        v: Result<T, metaclaw_kicad_web::ApiError>,
    ) -> Result<Value, String> {
        match v {
            Ok(v) => serde_json::to_value(v).map_err(|e| e.to_string()),
            Err(e) => Err(e.to_json()),
        }
    }

    /// One entry of an `apply` list: a `StepRequest` (`execute`, `undo`, `redo`) or a group operation.
    fn run_entry(session: &ProjectSession, entry: &Value) -> Result<Value, String> {
        if let Some(label) = entry.get("beginGroup") {
            let Some(label) = label.as_str() else {
                return Err(
                    r#"{"kind":"bad_command","message":"beginGroup takes a label"}"#.into(),
                );
            };
            return to_value(session.begin_group(label));
        }
        if entry.get("endGroup").is_some() {
            return to_value(session.end_group());
        }
        if entry.get("cancelGroup").is_some() {
            return to_value(session.cancel_group());
        }
        to_value(session.step_json(&entry.to_string()))
    }

    pub fn cmd_apply(args: &[String]) -> Outcome {
        let a = match parse_args(
            args,
            &["--project", "--commands", "--out"],
            &["--allow-refusals", "--json"],
        ) {
            Ok(a) => a,
            Err(o) => return o,
        };
        let (input, name, commands, out) = match (
            a.input(),
            a.need("--project"),
            a.need("--commands"),
            a.need("--out"),
        ) {
            (Ok(i), Ok(n), Ok(c), Ok(o)) => (i, n, c, o),
            (Err(o), ..) | (_, Err(o), ..) | (_, _, Err(o), _) | (.., Err(o)) => return o,
        };
        let text = match std::fs::read_to_string(commands) {
            Ok(t) => t,
            Err(e) => return Outcome::Fail(format!("cannot read {commands}: {e}")),
        };
        let list: Vec<Value> = match serde_json::from_str::<Value>(&text) {
            Ok(Value::Array(l)) => l,
            Ok(Value::Object(o)) => match o.get("steps") {
                Some(Value::Array(l)) => l.clone(),
                _ => {
                    return Outcome::Usage(format!(
                        "{commands}: a list of steps, or {{\"steps\": [...]}}"
                    ));
                }
            },
            Ok(_) => {
                return Outcome::Usage(format!(
                    "{commands}: a list of steps, or {{\"steps\": [...]}}"
                ));
            }
            Err(e) => return Outcome::Fail(format!("{commands}: {e}")),
        };
        let set = match load(input) {
            Ok(s) => s,
            Err(o) => return o,
        };
        let session = match set.open_project(name, true) {
            Ok(s) => s,
            Err(e) => return fail(e),
        };
        let mut replies = Vec::with_capacity(list.len());
        let mut refused = 0usize;
        for (i, entry) in list.iter().enumerate() {
            match run_entry(&session, entry) {
                Ok(v) => replies.push(serde_json::json!({ "index": i, "ok": true, "value": v })),
                Err(e) => {
                    refused += 1;
                    let error: Value = serde_json::from_str(&e).unwrap_or(Value::String(e.clone()));
                    replies.push(serde_json::json!({ "index": i, "ok": false, "error": error }));
                    if !a.has("--allow-refusals") {
                        return Outcome::Fail(format!("step {i} was refused: {e}"));
                    }
                }
            }
        }
        let lean = match set.lean_files(name) {
            Ok(l) => l,
            Err(e) => return fail(e),
        };
        let mut written = 0usize;
        for p in &lean {
            let bytes = match set.current_bytes(p) {
                Ok(b) => b,
                Err(e) => return fail(e),
            };
            let target = Path::new(out).join(p);
            if let Err(o) = write_out(&target.to_string_lossy(), &bytes) {
                return o;
            }
            written += 1;
        }
        if a.has("--json") {
            let report = serde_json::json!({
                "steps": replies,
                "refused": refused,
                "revision": session.revision(),
                "written": written,
            });
            match serde_json::to_string_pretty(&report) {
                Ok(t) => println!("{t}"),
                Err(e) => return fail(e),
            }
        } else {
            println!(
                "{} steps ({refused} refused), revision {}, wrote {written} files under {out}",
                list.len(),
                session.revision()
            );
        }
        Outcome::Ok
    }

    /// `netlist <folder|zip> --project <name> [--out <file>] [--source <s>] [--date <d>]`: the KiCad netlist the
    /// browser's `sch.netlist()` makes (header source defaults to the root schematic's workspace path).
    #[cfg(feature = "sch")]
    pub fn cmd_netlist(args: &[String]) -> Outcome {
        let a = match parse_args(args, &["--project", "--out", "--source", "--date"], &[]) {
            Ok(a) => a,
            Err(o) => return o,
        };
        let (input, name) = match (a.input(), a.need("--project")) {
            (Ok(i), Ok(n)) => (i, n),
            (Err(o), _) | (_, Err(o)) => return o,
        };
        let set = match load(input) {
            Ok(s) => s,
            Err(o) => return o,
        };
        let session = match set.open_project(name, false) {
            Ok(s) => s,
            Err(e) => return fail(e),
        };
        let text = match session.sch_netlist(a.one("--source"), a.one("--date")) {
            Ok(t) => t,
            Err(e) => return fail(e),
        };
        match a.one("--out") {
            Some(out) => match write_out(out, text.as_bytes()) {
                Ok(()) => {
                    println!("wrote {out} ({} bytes)", text.len());
                    Outcome::Ok
                }
                Err(o) => o,
            },
            None => {
                print!("{text}");
                Outcome::Ok
            }
        }
    }

    /// `draw-sheet <folder|zip> --project <name> --sheet <path> [--out <file>]` or `... --all --out <folder>`:
    /// the drawing of one sheet instance as `sch.drawing(sheet)` answers it (`SheetDrawing & { revision, file
    /// }`); `--all` writes one `sheet-<n>.json` per instance and `index.json` (the `SheetNode` rows, each with
    /// its `drawing` file name, bytes and native drawing time).
    #[cfg(feature = "sch")]
    pub fn cmd_draw_sheet(args: &[String]) -> Outcome {
        let a = match parse_args(args, &["--project", "--sheet", "--out"], &["--all"]) {
            Ok(a) => a,
            Err(o) => return o,
        };
        let (input, name) = match (a.input(), a.need("--project")) {
            (Ok(i), Ok(n)) => (i, n),
            (Err(o), _) | (_, Err(o)) => return o,
        };
        let set = match load(input) {
            Ok(s) => s,
            Err(o) => return o,
        };
        let session = match set.open_project(name, false) {
            Ok(s) => s,
            Err(e) => return fail(e),
        };
        let drawing = |sheet: &str| -> Result<(String, f64), Outcome> {
            let t = std::time::Instant::now();
            let d = session.sch_drawing(sheet).map_err(fail)?;
            let text = serde_json::to_string(&d).map_err(fail)?;
            Ok((text, t.elapsed().as_secs_f64() * 1e3))
        };
        if a.has("--all") {
            let out = match a.need("--out") {
                Ok(o) => o,
                Err(o) => return o,
            };
            let tree = match session.sch_tree() {
                Ok(t) => t,
                Err(e) => return fail(e),
            };
            let mut index = Vec::with_capacity(tree.len());
            for (n, node) in tree.iter().enumerate() {
                let (text, ms) = match drawing(&node.path) {
                    Ok(x) => x,
                    Err(o) => return o,
                };
                let file = format!("sheet-{n}.json");
                if let Err(o) = write_out(
                    &Path::new(out).join(&file).to_string_lossy(),
                    text.as_bytes(),
                ) {
                    return o;
                }
                println!(
                    "{:<40} {:>9} bytes {:>8.2} ms  {}",
                    node.human_path,
                    text.len(),
                    ms,
                    file
                );
                let mut row = match serde_json::to_value(node) {
                    Ok(v) => v,
                    Err(e) => return fail(e),
                };
                if let Some(o) = row.as_object_mut() {
                    o.insert("drawing".into(), Value::from(file));
                    o.insert("bytes".into(), Value::from(text.len()));
                    o.insert("ms".into(), Value::from((ms * 1e3).round() / 1e3));
                }
                index.push(row);
            }
            let text = match serde_json::to_string_pretty(&index) {
                Ok(t) => t,
                Err(e) => return fail(e),
            };
            return match write_out(
                &Path::new(out).join("index.json").to_string_lossy(),
                text.as_bytes(),
            ) {
                Ok(()) => {
                    println!("wrote {} drawings and index.json under {out}", tree.len());
                    Outcome::Ok
                }
                Err(o) => o,
            };
        }
        let sheet = match a.need("--sheet") {
            Ok(s) => s,
            Err(o) => return o,
        };
        let (text, _) = match drawing(sheet) {
            Ok(x) => x,
            Err(o) => return o,
        };
        match a.one("--out") {
            Some(out) => match write_out(out, text.as_bytes()) {
                Ok(()) => {
                    println!("wrote {out} ({} bytes)", text.len());
                    Outcome::Ok
                }
                Err(o) => o,
            },
            None => {
                println!("{text}");
                Outcome::Ok
            }
        }
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn civil_dates() {
            assert_eq!(super::civil(0), (1970, 1, 1));
            assert_eq!(super::civil(20_407), (2025, 11, 15));
            assert_eq!(super::civil(11_017), (2000, 3, 1));
            assert_eq!(super::civil(11_016), (2000, 2, 29));
        }
    }
}

/// The board subcommands (feature `pcb`): the code the browser's `KicadProject.board_*` run, on one board file
/// and the `.kicad_pro` beside it.
#[cfg(feature = "pcb")]
mod board_cli {
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    use metaclaw_kicad::{Document, parse_bytes};
    use metaclaw_kicad_web::board::{BOARD_WIDE_LAYER, BoardModel, Slot, cls};
    use serde_json::{Value, json};

    use super::Outcome;

    fn ms(t: Instant) -> f64 {
        (t.elapsed().as_secs_f64() * 1e6).round() / 1e3
    }

    /// The board document and the `.kicad_pro` of the same stem beside it (if any), with the parse time.
    fn open(path: &str) -> Result<(Document, Option<String>, f64), Outcome> {
        let bytes =
            std::fs::read(path).map_err(|e| Outcome::Fail(format!("cannot read {path}: {e}")))?;
        let t = Instant::now();
        let doc = parse_bytes(&bytes).map_err(|e| Outcome::Fail(format!("{path}: {e}")))?;
        let parse = ms(t);
        let pro = Path::new(path).with_extension("kicad_pro");
        let pro = std::fs::read_to_string(&pro).ok();
        Ok((doc, pro, parse))
    }

    fn file_name(path: &str) -> String {
        Path::new(path)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.to_string())
    }

    fn class_name(c: u32) -> &'static str {
        match c {
            cls::SEG => "SEG",
            cls::CIRCLE => "CIRCLE",
            cls::SHAPE => "SHAPE",
            cls::ZONE => "ZONE",
            cls::LINE => "LINE",
            cls::ZONE_OUTLINE => "ZONE_OUTLINE",
            cls::KEEPOUT => "KEEPOUT",
            cls::TEXT => "TEXT",
            _ => "DRILL",
        }
    }

    pub fn cmd_render_stats(args: &[String]) -> Outcome {
        let (files, flags) = super::split_flags(args);
        if let Some(f) = flags.iter().find(|f| **f != "--json" && **f != "--editor") {
            return Outcome::Usage(format!("unknown option {f}"));
        }
        let [path] = files.as_slice() else {
            return Outcome::Usage("render-stats needs exactly one board file".into());
        };
        let (doc, pro, parse_ms) = match open(path) {
            Ok(o) => o,
            Err(o) => return o,
        };
        let t = Instant::now();
        let mut m = match BoardModel::open(&file_name(path), &doc, pro.as_deref(), None) {
            Ok(m) => m,
            Err(e) => return Outcome::Fail(e.to_string()),
        };
        let model_ms = ms(t);
        let order = m.default_priority();
        let t = Instant::now();
        let first = match m.layers(&doc, &order, cls::LAYER_ALL & !cls::ZONE) {
            Ok(s) => s,
            Err(e) => return Outcome::Fail(e.to_string()),
        };
        let drills = m.drills();
        let outline = m.outline();
        let first_ms = ms(t);
        let mut zones = Vec::new();
        let t_all = Instant::now();
        for l in m.fill_layers().to_vec() {
            let t = Instant::now();
            let slot = match m.layers(&doc, &[l], cls::ZONE) {
                Ok(mut s) => s.pop(),
                Err(e) => return Outcome::Fail(e.to_string()),
            };
            zones.push((l, ms(t), slot));
        }
        let zones_ms = ms(t_all);
        let mut slots: Vec<&Slot> = first.iter().collect();
        slots.extend(zones.iter().filter_map(|(_, _, s)| s.as_ref()));
        let mut per_class: Vec<(u32, u32, usize, usize)> = Vec::new();
        for s in slots.iter().copied().chain([&drills, &outline]) {
            if s.count == 0 {
                continue;
            }
            match per_class.iter_mut().find(|c| c.0 == s.cls) {
                Some(c) => {
                    c.1 += s.count;
                    c.2 += 1;
                    c.3 += s.byte_len();
                }
                None => per_class.push((s.cls, s.count, 1, s.byte_len())),
            }
        }
        per_class.sort_by_key(|c| c.0);
        let bytes: usize = per_class.iter().map(|c| c.3).sum();
        let summary = m.summary();
        let calls = slots.len() + usize::from(drills.count > 0) + usize::from(outline.count > 0);
        let t = Instant::now();
        let scene = m.scene3d();
        let scene3d_ms = ms(t);
        drop(scene);
        // `--editor`: what making the board editable costs, and its parts (each part on the crate's public API,
        // as the editor's `open` runs them; the parts are timed apart from the whole).
        let editor = if flags.contains(&"--editor") {
            use metaclaw_kicad_pcb::{
                Board, Connectivity, Copper, LiveRender, PickIndex, ProjectRules, Untrusted,
            };
            let rules = pro
                .as_deref()
                .and_then(|p| ProjectRules::parse(p).ok())
                .unwrap_or_else(ProjectRules::kicad_defaults);
            let t = Instant::now();
            let Ok(mut b) = Board::build(&doc) else {
                return Outcome::Fail("the board does not build".into());
            };
            b.apply_rules(&rules);
            let board_ms = ms(t);
            let t = Instant::now();
            drop(PickIndex::build(&b));
            let pick_ms = ms(t);
            let t = Instant::now();
            drop(LiveRender::build(&b, &doc, true));
            let render_ms = ms(t);
            let t = Instant::now();
            let cu = Copper::build(&b, &doc);
            let copper_ms = ms(t);
            let t = Instant::now();
            let conn = Connectivity::build(&b, &cu, &Untrusted::new());
            let conn_ms = ms(t);
            let unconnected = conn.unconnected();
            let t = Instant::now();
            let converted = m.ensure_editor(&doc);
            let whole_ms = ms(t);
            json!({ "openMs": whole_ms, "converted": converted.is_ok(), "boardMs": board_ms, "pickMs": pick_ms,
                    "renderWithFillsMs": render_ms, "copperMs": copper_ms, "connectivityMs": conn_ms,
                    "unconnected": unconnected })
        } else {
            Value::Null
        };
        let report = json!({
            "scene3dMs": scene3d_ms,
            "editor": editor,
            "board": path,
            "items": m.ids.allocated(),
            "itemCapacity": m.ids.capacity(),
            "counts": summary.counts,
            "parseMs": parse_ms,
            "modelMs": model_ms,
            "firstSlotsMs": first_ms,
            "zonesMs": zones_ms,
            "zoneLayers": zones.iter().map(|(l, t, s)| json!({
                "layer": l,
                "name": summary.layers[*l as usize].name,
                "ms": t,
                "triangles": s.as_ref().map_or(0, |s| s.count),
                "vertices": s.as_ref().map_or(0, |s| s.floats.len() / 2),
            })).collect::<Vec<_>>(),
            "slots": calls,
            "bytes": bytes,
            "classes": per_class.iter().map(|c| json!({
                "cls": c.0, "name": class_name(c.0), "records": c.1, "slots": c.2, "bytes": c.3,
            })).collect::<Vec<_>>(),
            "note": "native release timings of the same code the module runs; the module's are measured in the browser",
        });
        if flags.contains(&"--json") {
            match serde_json::to_string_pretty(&report) {
                Ok(t) => println!("{t}"),
                Err(e) => return Outcome::Fail(e.to_string()),
            }
        } else {
            println!(
                "{path}: {} items (capacity {}), parse {parse_ms} ms, model {model_ms} ms, first slots {first_ms} ms, zones {zones_ms} ms",
                m.ids.allocated(),
                m.ids.capacity()
            );
            for c in &per_class {
                println!(
                    "  {:<13} {:>9} records in {:>3} slots, {:>10} bytes",
                    class_name(c.0),
                    c.1,
                    c.2,
                    c.3
                );
            }
            for (l, t, s) in &zones {
                println!(
                    "  zone {:<8} {t:>8} ms, {} triangles",
                    summary.layers[*l as usize].name,
                    s.as_ref().map_or(0, |s| s.count)
                );
            }
            println!("  {calls} non-empty slots, {bytes} bytes");
        }
        Outcome::Ok
    }

    fn write(path: &Path, bytes: &[u8]) -> Result<(), Outcome> {
        std::fs::write(path, bytes).map_err(|e| Outcome::Fail(format!("{}: {e}", path.display())))
    }

    /// One array as a little-endian `.bin` file and its row of `slots.json` / `scene3d.json`.
    fn array<T: Copy>(
        dir: &Path,
        name: &str,
        ty: &str,
        values: &[T],
        le: fn(T) -> Vec<u8>,
    ) -> Result<Value, Outcome> {
        let mut bytes = Vec::with_capacity(std::mem::size_of_val(values));
        for &v in values {
            bytes.extend(le(v));
        }
        write(&dir.join(name), &bytes)?;
        Ok(json!({ "file": name, "type": ty, "length": values.len() }))
    }

    fn f32s(v: f32) -> Vec<u8> {
        v.to_le_bytes().to_vec()
    }
    fn u32s(v: u32) -> Vec<u8> {
        v.to_le_bytes().to_vec()
    }
    fn u16s(v: u16) -> Vec<u8> {
        v.to_le_bytes().to_vec()
    }
    fn u8s(v: u8) -> Vec<u8> {
        vec![v]
    }

    fn slot_row(dir: &Path, s: &Slot) -> Result<Value, Outcome> {
        let f = Slot::fields(s.cls);
        let stem = format!("{}-{}", s.layer, s.cls);
        let mut arrays = serde_json::Map::new();
        let name = |field: &str| format!("{stem}-{field}.bin");
        arrays.insert(
            f.floats.into(),
            array(dir, &name(f.floats), "f32", &s.floats, f32s)?,
        );
        arrays.insert(
            f.items.into(),
            array(dir, &name(f.items), "u32", &s.items, u32s)?,
        );
        if let Some(n) = f.indices {
            arrays.insert(n.into(), array(dir, &name(n), "u32", &s.indices, u32s)?);
        }
        if let Some(n) = f.bytes {
            arrays.insert(n.into(), array(dir, &name(n), "u8", &s.bytes, u8s)?);
        }
        if let Some(n) = f.flags {
            arrays.insert(n.into(), array(dir, &name(n), "u16", &s.flags, u16s)?);
        }
        Ok(json!({ "layer": s.layer, "cls": s.cls, "count": s.count, "arrays": arrays }))
    }

    pub fn cmd_dump_slots(args: &[String]) -> Outcome {
        let mut input: Option<&str> = None;
        let mut out: Option<PathBuf> = None;
        let mut fills = false;
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--out" => {
                    let Some(v) = args.get(i + 1) else {
                        return Outcome::Usage("--out needs a folder".into());
                    };
                    out = Some(PathBuf::from(v));
                    i += 2;
                }
                "--fills" => {
                    fills = true;
                    i += 1;
                }
                a if a.starts_with("--") => return Outcome::Usage(format!("unknown option {a}")),
                a if input.is_none() => {
                    input = Some(a);
                    i += 1;
                }
                a => return Outcome::Usage(format!("unexpected argument {a}")),
            }
        }
        let (Some(path), Some(dir)) = (input, out) else {
            return Outcome::Usage("dump-slots needs a board file and --out <folder>".into());
        };
        if let Err(e) = std::fs::create_dir_all(&dir) {
            return Outcome::Fail(format!("{}: {e}", dir.display()));
        }
        let (doc, pro, _) = match open(path) {
            Ok(o) => o,
            Err(o) => return o,
        };
        let mut m = match BoardModel::open(&file_name(path), &doc, pro.as_deref(), None) {
            Ok(m) => m,
            Err(e) => return Outcome::Fail(e.to_string()),
        };
        let mask = if fills {
            cls::LAYER_ALL
        } else {
            cls::LAYER_ALL & !cls::ZONE
        };
        let order = m.default_priority();
        let mut slots = match m.layers(&doc, &order, mask) {
            Ok(s) => s,
            Err(e) => return Outcome::Fail(e.to_string()),
        };
        slots.push(m.drills());
        slots.push(m.outline());
        let mut rows = Vec::with_capacity(slots.len());
        let mut bytes = 0usize;
        for s in &slots {
            bytes += s.byte_len();
            match slot_row(&dir, s) {
                Ok(r) => rows.push(r),
                Err(o) => return o,
            }
        }
        let summary = m.summary();
        let s3 = m.scene3d();
        let mut scene = match serde_json::to_value(json!({
            "laminateBottom": s3.laminate_bottom,
            "laminateTop": s3.laminate_top,
            "totalThickness": s3.total_thickness,
            "stackAssumed": s3.stack_assumed,
            "copper": s3.copper,
            "masks": s3.masks,
            "dielectrics": s3.dielectrics,
        })) {
            Ok(v) => v,
            Err(e) => return Outcome::Fail(e.to_string()),
        };
        let mut arrays = serde_json::Map::new();
        let s3arrays: [(&str, Result<Value, Outcome>); 11] = [
            (
                "substratePositions",
                array(
                    &dir,
                    "scene3d-substratePositions.bin",
                    "f32",
                    &s3.substrate_positions,
                    f32s,
                ),
            ),
            (
                "substrateIndices",
                array(
                    &dir,
                    "scene3d-substrateIndices.bin",
                    "u32",
                    &s3.substrate_indices,
                    u32s,
                ),
            ),
            (
                "wallCoords",
                array(&dir, "scene3d-wallCoords.bin", "f32", &s3.wall_coords, f32s),
            ),
            (
                "wallStarts",
                array(&dir, "scene3d-wallStarts.bin", "u32", &s3.wall_starts, u32s),
            ),
            (
                "wallHole",
                array(&dir, "scene3d-wallHole.bin", "u8", &s3.wall_hole, u8s),
            ),
            (
                "drills",
                array(&dir, "scene3d-drills.bin", "f32", &s3.drills, f32s),
            ),
            (
                "drillFlags",
                array(&dir, "scene3d-drillFlags.bin", "u8", &s3.drill_flags, u8s),
            ),
            (
                "drillItems",
                array(&dir, "scene3d-drillItems.bin", "u32", &s3.drill_items, u32s),
            ),
            (
                "bodies",
                array(&dir, "scene3d-bodies.bin", "f32", &s3.bodies, f32s),
            ),
            (
                "bodyFlags",
                array(&dir, "scene3d-bodyFlags.bin", "u8", &s3.body_flags, u8s),
            ),
            (
                "bodyItems",
                array(&dir, "scene3d-bodyItems.bin", "u32", &s3.body_items, u32s),
            ),
        ];
        for (name, row) in s3arrays {
            match row {
                Ok(r) => {
                    arrays.insert(name.into(), r);
                }
                Err(o) => return o,
            }
        }
        if let Some(o) = scene.as_object_mut() {
            o.insert("arrays".into(), Value::Object(arrays));
            o.insert("cutHoles".into(), Value::from(s3.cut_holes));
        }
        let files: [(&str, Value); 3] = [
            (
                "summary.json",
                serde_json::to_value(&summary).unwrap_or(Value::Null),
            ),
            ("slots.json", Value::Array(rows)),
            ("scene3d.json", scene),
        ];
        for (name, v) in files {
            let text = match serde_json::to_string_pretty(&v) {
                Ok(t) => t,
                Err(e) => return Outcome::Fail(e.to_string()),
            };
            if let Err(o) = write(&dir.join(name), text.as_bytes()) {
                return o;
            }
        }
        println!(
            "wrote {} slots ({} bytes{}), summary.json and scene3d.json under {}; board-wide slots have layer {BOARD_WIDE_LAYER}",
            slots.len(),
            bytes,
            if fills {
                ", zone fills included"
            } else {
                ", no zone fills"
            },
            dir.display()
        );
        Outcome::Ok
    }
}

fn usage() -> String {
    let mut text = String::from("usage: metaclaw-kicad <subcommand> ...\n");
    for s in SUBCOMMANDS {
        text.push_str(&format!("  {:<36} {}\n", s.usage, s.summary));
    }
    text
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(name) = args.first() else {
        eprint!("{}", usage());
        return ExitCode::from(2);
    };
    if name == "--help" || name == "help" {
        print!("{}", usage());
        return ExitCode::SUCCESS;
    }
    let Some(sub) = SUBCOMMANDS.iter().find(|s| s.name == name) else {
        eprint!("unknown subcommand {name:?}\n{}", usage());
        return ExitCode::from(2);
    };
    match (sub.run)(&args[1..]) {
        Outcome::Ok => ExitCode::SUCCESS,
        Outcome::Fail(m) => {
            eprintln!("metaclaw-kicad {}: {m}", sub.name);
            ExitCode::from(1)
        }
        Outcome::Usage(m) => {
            eprintln!(
                "metaclaw-kicad {}: {m}\nusage: metaclaw-kicad {}",
                sub.name, sub.usage
            );
            ExitCode::from(2)
        }
    }
}
