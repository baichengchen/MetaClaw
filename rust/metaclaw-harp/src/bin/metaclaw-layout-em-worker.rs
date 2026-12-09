//! File-bound leaf-worker transport; the runtime owns its process lifetime.
use metaclaw_harp::layout_em;
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};
#[cfg(feature = "canonical-cuda")]
#[path = "../two_port/cuda_owner.rs"]
mod cuda_owner;

/// Group choice for concurrent native runs (PG-1), free of platform calls so
/// that its unit tests run on every host. A run goes to the group with the most
/// idle processors per run, idle / (this worker's active runs there + 1); ties
/// keep the starting group, then the groups after it in order.
#[cfg(any(windows, test))]
mod group_choice {
    /// The group for one more run beside `runs`, the (slot, group) of this
    /// worker's active runs.
    pub fn best(start: usize, idle: &[f64], runs: &[(usize, usize)]) -> usize {
        let share = |g: usize| {
            let active = runs.iter().filter(|(_, r)| *r == g).count();
            idle[g] / (active + 1) as f64
        };
        let mut best = start;
        for step in 1..idle.len() {
            let g = (start + step) % idle.len();
            if share(g) > share(best) {
                best = g;
            }
        }
        best
    }

    /// Admission of the run in `slot`. Called in admission order with the
    /// slots of the other active runs: runs absent from `others` have ended
    /// and are forgotten; then the run's group is chosen and recorded.
    pub fn admit(
        runs: &mut Vec<(usize, usize)>,
        idle: &[f64],
        start: usize,
        slot: usize,
        others: &[usize],
    ) -> usize {
        runs.retain(|(s, _)| others.contains(s));
        let group = best(start, idle, runs);
        runs.push((slot, group));
        group
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Groups of `n` runs admitted together (slot s beside slots 0..s).
        fn together(idle: &[f64], start: usize, n: usize) -> Vec<usize> {
            let mut runs = Vec::new();
            let groups = (0..n)
                .map(|slot| admit(&mut runs, idle, start, slot, &(0..slot).collect::<Vec<_>>()))
                .collect();
            assert_eq!(runs.len(), n);
            groups
        }

        #[test]
        fn quiet_host_alternates_groups_in_admission_order() {
            assert_eq!(together(&[56., 56.], 0, 6), [0, 1, 0, 1, 0, 1]);
            assert_eq!(together(&[56., 56.], 1, 6), [1, 0, 1, 0, 1, 0]);
        }

        #[test]
        fn busy_group_receives_runs_in_proportion_to_its_idle_processors() {
            assert_eq!(together(&[20., 56.], 0, 6), [1, 1, 0, 1, 1, 1]);
            assert_eq!(together(&[1., 50.], 0, 6), [1; 6]);
            assert_eq!(together(&[50., 1.], 1, 6), [0; 6]);
        }

        #[test]
        fn ties_keep_the_starting_group_then_the_following_ones() {
            assert_eq!(together(&[10., 10., 10.], 1, 6), [1, 2, 0, 1, 2, 0]);
            assert_eq!(best(2, &[10., 10., 10.], &[]), 2);
        }

        #[test]
        fn ended_runs_are_forgotten_and_their_slots_reused() {
            let idle = [56., 56.];
            let mut runs = Vec::new();
            for slot in 0..4 {
                let others: Vec<_> = (0..slot).collect();
                admit(&mut runs, &idle, 0, slot, &others);
            }
            assert_eq!(runs, [(0, 0), (1, 1), (2, 0), (3, 1)]);
            // Runs in slots 0 and 1 ended; slot 0 is reused beside 2 and 3.
            assert_eq!(admit(&mut runs, &idle, 0, 0, &[2, 3]), 0);
            assert_eq!(runs, [(2, 0), (3, 1), (0, 0)]);
            assert_eq!(admit(&mut runs, &idle, 0, 1, &[2, 3, 0]), 1);
            assert_eq!(runs, [(2, 0), (3, 1), (0, 0), (1, 1)]);
            // A new dispatch starts with no other active run.
            assert_eq!(admit(&mut runs, &idle, 0, 0, &[]), 0);
            assert_eq!(runs, [(0, 0)]);
        }

        #[test]
        fn main_thread_goes_to_the_idlest_group() {
            assert_eq!(best(0, &[1., 50.], &[]), 1);
            assert_eq!(best(1, &[50., 1.], &[]), 0);
            assert_eq!(best(1, &[56., 56.], &[]), 1);
        }
    }
}

/// Windows processor groups for concurrent native runs (PG-1). A Windows 10
/// process starts in one processor group of at most 64 logical CPUs, and every
/// thread it creates stays there unless the program assigns it (Windows 11 and
/// Server 2022 span groups by default; there this module does nothing). When
/// the host runs an older build, has more than one active group and this
/// process's affinity is the whole of its starting group (no affinity chosen
/// by whoever started it), each native run's thread is moved, with that
/// group's full mask, to the group `group_choice` picks for it: the idle
/// processors of each group are measured once, over 250 ms before the job
/// starts, from the per-processor idle cycle counters. The group is chosen on
/// the dispatching thread at each admission, in admission order, so a quiet
/// host alternates groups whatever order the run threads start in; a group
/// another process keeps busy receives runs only in proportion to what it has
/// left. The run's thread then only applies the chosen group, before it
/// creates any solver thread, and its solver threads inherit it. The main
/// thread, which runs the optional field capture, is moved once before the job
/// to the group with the most idle processors. One group, a restricted
/// affinity or a refused call leave every thread where Windows put it.
/// Scheduling only: no input, order or result depends on it.
#[cfg(windows)]
mod processor_groups {
    use super::group_choice;
    use metaclaw_harp::layout_em::{NativeRunPlacement, set_native_run_placement};
    use std::{
        sync::{Mutex, OnceLock},
        time::Duration,
    };
    use windows_sys::Wdk::System::SystemServices::RtlGetVersion;
    use windows_sys::Win32::System::{
        SystemInformation::{GROUP_AFFINITY, OSVERSIONINFOW},
        Threading::{
            GetActiveProcessorCount, GetActiveProcessorGroupCount, GetCurrentThread,
            GetThreadGroupAffinity, SetThreadGroupAffinity,
        },
        WindowsProgramming::QueryIdleProcessorCycleTimeEx,
    };

    struct Groups {
        start: u16,
        counts: Vec<u32>,
        masks: Vec<usize>,
    }

    /// Idle processors per group at the first placement, and (slot, group) of
    /// this worker's active runs.
    struct Placement {
        idle: Vec<f64>,
        runs: Vec<(usize, usize)>,
    }

    static GROUPS: OnceLock<Option<Groups>> = OnceLock::new();
    static PLACEMENT: Mutex<Option<Placement>> = Mutex::new(None);

    /// First build of Windows Server 2022; Windows 11 builds are higher. From
    /// there on a process's threads span all groups by default, so the worker
    /// leaves placement to Windows.
    const SPANNING_BUILD: u32 = 20348;

    /// Token that leaves the run's thread where it is (no usable placement state).
    const UNPLACED: usize = usize::MAX;

    fn discover() -> Option<Groups> {
        let mut version = OSVERSIONINFOW {
            dwOSVersionInfoSize: std::mem::size_of::<OSVERSIONINFOW>() as u32,
            ..Default::default()
        };
        // SAFETY: `version` is a live, writable OSVERSIONINFOW whose size field
        // is set as RtlGetVersion requires; it reports the real build without
        // the application-manifest version lie of GetVersionEx.
        if unsafe { RtlGetVersion(&mut version) } != 0 || version.dwBuildNumber >= SPANNING_BUILD {
            return None;
        }
        // SAFETY: argument-free query.
        let count = unsafe { GetActiveProcessorGroupCount() };
        if count < 2 {
            return None;
        }
        let mut current = GROUP_AFFINITY::default();
        // SAFETY: the pseudo-handle of the calling thread is always valid and
        // `current` is a live, writable GROUP_AFFINITY for the call's duration.
        if unsafe { GetThreadGroupAffinity(GetCurrentThread(), &mut current) } == 0 {
            return None;
        }
        // SAFETY: plain query of a group number; no pointer is passed.
        let counts: Vec<u32> = (0..count)
            .map(|g| unsafe { GetActiveProcessorCount(g) })
            .collect();
        if counts.contains(&0) {
            return None;
        }
        let masks: Vec<usize> = counts
            .iter()
            .map(|&n| {
                if n >= usize::BITS {
                    usize::MAX
                } else {
                    (1usize << n) - 1
                }
            })
            .collect();
        // Respect an affinity chosen by whoever started the worker.
        (masks.get(usize::from(current.Group)) == Some(&current.Mask)).then_some(Groups {
            start: current.Group,
            counts,
            masks,
        })
    }

    /// Idle cycle counter of every active processor of `group`.
    fn idle_cycles(group: u16, count: u32) -> Option<Vec<u64>> {
        let mut cycles = vec![0u64; count as usize];
        let mut bytes = count.checked_mul(8)?;
        // SAFETY: `cycles` holds `count` u64 values, `bytes` states exactly that
        // capacity in bytes, and both stay alive and unaliased during the call.
        let done = unsafe { QueryIdleProcessorCycleTimeEx(group, &mut bytes, cycles.as_mut_ptr()) };
        (done != 0 && bytes as usize == cycles.len() * 8).then_some(cycles)
    }

    /// Idle processors of each group over 250 ms: each processor's idle cycles
    /// divided by those of the idlest processor (all cores run at one clock).
    /// Without a usable reading every group counts as fully idle.
    fn idle_processors(groups: &Groups) -> Vec<f64> {
        let read = || -> Option<Vec<Vec<u64>>> {
            (0..groups.counts.len())
                .map(|g| idle_cycles(g as u16, groups.counts[g]))
                .collect()
        };
        let fallback = || groups.counts.iter().map(|&n| f64::from(n)).collect();
        let Some(first) = read() else {
            return fallback();
        };
        std::thread::sleep(Duration::from_millis(250));
        let Some(second) = read() else {
            return fallback();
        };
        let deltas: Vec<Vec<f64>> = first
            .iter()
            .zip(&second)
            .map(|(a, b)| {
                a.iter()
                    .zip(b)
                    .map(|(a, b)| b.saturating_sub(*a) as f64)
                    .collect()
            })
            .collect();
        let idlest = deltas.iter().flatten().fold(0f64, |m, &d| m.max(d));
        if idlest <= 0. {
            return fallback();
        }
        deltas
            .iter()
            .map(|group| group.iter().map(|d| d / idlest).sum())
            .collect()
    }

    /// Run `choose` on the placement state, measuring it on first use; `None`
    /// on a single group, a restricted affinity or a poisoned lock.
    fn with_state(
        choose: impl FnOnce(&Groups, &mut Placement) -> usize,
    ) -> Option<(&'static Groups, usize)> {
        let groups = GROUPS.get().and_then(Option::as_ref)?;
        let mut state = PLACEMENT.lock().ok()?;
        let state = state.get_or_insert_with(|| Placement {
            idle: idle_processors(groups),
            runs: Vec::new(),
        });
        Some((groups, choose(groups, state)))
    }

    /// Move the calling thread to `group` with that group's full mask.
    fn move_to(groups: &Groups, group: usize) {
        let Some(&mask) = groups.masks.get(group) else {
            return;
        };
        let affinity = GROUP_AFFINITY {
            Mask: mask,
            Group: group as u16,
            Reserved: [0; 3],
        };
        // SAFETY: the pseudo-handle of the calling thread is always valid,
        // `affinity` is a fully initialised GROUP_AFFINITY with zero reserved
        // words and a mask of active processors only, and a null previous
        // affinity pointer is permitted. A refusal keeps the inherited group.
        let _ =
            unsafe { SetThreadGroupAffinity(GetCurrentThread(), &affinity, std::ptr::null_mut()) };
    }

    /// Native-run admission, on the dispatching thread in admission order.
    fn choose(slot: usize, others: &[usize]) -> usize {
        with_state(|groups, state| {
            group_choice::admit(
                &mut state.runs,
                &state.idle,
                usize::from(groups.start),
                slot,
                others,
            )
        })
        .map_or(UNPLACED, |(_, group)| group)
    }

    /// First call on the native-run thread: apply the group chosen at admission.
    fn apply(group: usize) {
        if let Some(groups) = GROUPS.get().and_then(Option::as_ref) {
            move_to(groups, group);
        }
    }

    /// The field capture runs on the main thread after the scattering runs, and
    /// its solver threads inherit the main thread's group: place it once, before
    /// the job, in the group with the most idle processors. This call also
    /// takes the one measurement.
    pub fn place_main() {
        if let Some((groups, group)) = with_state(|groups, state| {
            group_choice::best(usize::from(groups.start), &state.idle, &state.runs)
        }) {
            move_to(groups, group);
        }
    }

    pub fn register() {
        if GROUPS.get_or_init(discover).is_some() {
            set_native_run_placement(NativeRunPlacement { choose, apply });
        }
    }

    pub fn eligible() -> bool {
        GROUPS.get().is_some_and(Option::is_some)
    }
}

fn save(path: &Path, value: &Value) -> Result<(), Box<dyn std::error::Error>> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    serde_json::to_writer(&mut file, value)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    Ok(())
}
#[cfg(windows)]
fn board_cpu_group_placement() -> bool {
    processor_groups::eligible()
}
#[cfg(not(windows))]
fn board_cpu_group_placement() -> bool {
    false
}

fn capabilities() -> Value {
    json!({"schema":"metaclaw.layout-em-worker-capabilities/1","request_schema":"metaclaw.layout-em-request/1","input_schemas":[layout_em::INPUT_SCHEMA,layout_em::BOARD_INPUT_SCHEMA,layout_em::STACK_INPUT_SCHEMA],"protocol_version":1,"available":true,"ready":true,"worker_version":env!("CARGO_PKG_VERSION"),"engine":"harp_fdtd","analysis_kinds":["layout_scattering"],"em_analysis_kinds":["harp_fdtd"],"leaf_worker":true,"external_engines":false,"gpu":cfg!(feature="canonical-cuda"),"gpu_precision":"float64","gpu_admission":"Requested device availability and free memory checked before execution; no CPU fallback","physical_qualified":false,"limits":layout_em::LIMITS,"board_limits":layout_em::BOARD_LIMITS,"board_ports":{"minimum":2,"maximum":null,"admission":"memory and estimated work","default_reference_ohms":50.0,"per_port_reference_ohms":true,"line_mode":{"input_fields":["plane_offset_mm","probe_spacing_mm"],"device":"cuda","basis":"observed quasi-TEM voltage waves","calibration_jobs":false,"circuit_export_ready":false},"port_order":"P1..PN","two_port_dataset_schema":"metahz.layout-em-dataset/2","multiport_dataset_schema":"metahz.layout-em-dataset/3"},"deembed":{"schema":layout_em::deembed::SCHEMA,"input_field":"deembed","input_schemas":[layout_em::INPUT_SCHEMA,layout_em::BOARD_INPUT_SCHEMA,layout_em::STACK_INPUT_SCHEMA],"result_field":"deembed","raw_s":"s","statuses":["applied","refused"],"method":"analytic uniform feed-line fixture removal","line_values":"caller-stated","calibration":false,"unsupported_with":["line_mode","base_mesh_only","excitation_ports"]},"field_capture":{"input_schema":layout_em::BOARD_INPUT_SCHEMA,"input_schemas":[layout_em::BOARD_INPUT_SCHEMA,layout_em::STACK_INPUT_SCHEMA],"header_schema":"metahz.field-capture/1","reference_schema":"metahz.field-capture-reference/1","components":["ez","hx","hy","ex","ey"],"default_mesh_level":"half_step","default_max_capture_bytes":536870912}})
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(feature = "canonical-cuda")]
    cuda_owner::register()?;
    #[cfg(windows)]
    processor_groups::register();
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.first().is_some_and(|a| a == "--capabilities") {
        let mut advertised = capabilities();
        if board_cpu_group_placement() {
            advertised["board_cpu_group_placement"] = json!("windows_pg1_idle_group_v1");
        }
        if args.len() == 1 {
            println!("{advertised}");
            return Ok(());
        }
        if args.len() == 2 {
            return save(&PathBuf::from(&args[1]), &advertised);
        }
        return Err("usage: --capabilities [NEW_OUTPUT.json]".into());
    }
    if args.first().is_some_and(|a| a == "--reevaluate") {
        if args.len() != 3 {
            return Err("usage: --reevaluate RESULT.json NEW_RESULT.json".into());
        }
        let stored: Value = serde_json::from_reader(std::io::BufReader::new(fs::File::open(
            PathBuf::from(&args[1]),
        )?))?;
        let updated = layout_em::reevaluate_result(&stored)?;
        return save(&PathBuf::from(&args[2]), &updated);
    }
    if args.len() != 2 {
        return Err("usage: metaclaw-layout-em-worker INPUT.json NEW_OUTPUT_DIR".into());
    }
    let input = PathBuf::from(&args[0]);
    let output = PathBuf::from(&args[1]);
    let byte_count = fs::metadata(&input)?.len();
    if byte_count > 4 * 1024 * 1024 {
        // Bound raw transport by available host capacity before deserializing
        // larger inputs. The schema-specific request budget is checked below.
        layout_em::admit_input_bytes(
            &json!({
                "schema":layout_em::BOARD_INPUT_SCHEMA,
                "settings":{"memory_limit_mb":0,"cpu_threads":0}
            }),
            byte_count,
        )?;
    }
    // Stream the JSON rather than retaining a second whole input allocation.
    let parsed =
        serde_json::from_reader::<_, Value>(std::io::BufReader::new(fs::File::open(&input)?));
    fs::create_dir(&output)?;
    fs::copy(&input, output.join("input.json"))?;
    let result = parsed.map_err(|e| e.to_string()).and_then(|v| {
        if v.as_object().is_none_or(|o| o.len() != 2)
            || v["schema"] != "metaclaw.layout-em-request/1"
        {
            return Err("Layout request schema refused".into());
        }
        layout_em::admit_input_bytes(&v["input"], byte_count)?;
        #[cfg(windows)]
        processor_groups::place_main();
        let (mut dataset, capture) =
            layout_em::Compiled::run_with_capture(&v["input"], &|| false, &mut |_, _| {})?;
        if let Some(capture) = capture {
            dataset["field_capture"] = capture.write(&output).map_err(|error| error.to_string())?;
        }
        Ok(dataset)
    });
    match result {
        Ok(dataset) => save(
            &output.join("result.json"),
            &json!({"schema":"metaclaw.layout-em-result/1","status":"completed","physical_qualified":false,"installed_runtime_admitted":false,"dataset":dataset}),
        )?,
        Err(error) => {
            let diagnostic = error
                .split_once("; modal_diagnostic_json=")
                .and_then(|(_, value)| serde_json::from_str::<serde_json::Value>(value).ok());
            if let Some(dataset) = &diagnostic {
                save(&output.join("diagnostic-dataset.json"), dataset)?;
            }
            let mut failure = json!({"schema":"metaclaw.layout-em-result/1","status":"failed","physical_qualified":false,"installed_runtime_admitted":false,"error":error});
            if let Some(dataset) = diagnostic {
                failure["diagnostic_dataset"] = dataset;
            }
            save(&output.join("failure.json"), &failure)?;
            return Err("Native layout EM failed; see bounded failure evidence".into());
        }
    }
    println!("{}", output.join("result.json").display());
    Ok(())
}

#[cfg(test)]
mod capability_tests {
    #[test]
    fn capabilities_name_the_optional_deembed_block() {
        let capabilities = super::capabilities();
        let deembed = &capabilities["deembed"];
        assert_eq!(deembed["schema"], "metaclaw.layout-em-deembed/1");
        assert_eq!(deembed["input_field"], "deembed");
        assert_eq!(deembed["input_schemas"], capabilities["input_schemas"]);
        assert_eq!(deembed["calibration"], false);
    }
}
