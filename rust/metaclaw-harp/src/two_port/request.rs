//! Admission of the compiled two-view request, ported from `_admit`.
//! Contradictory views and resources are rejected before any allocation.
use super::{LEGACY, TwoPortError, rejected};
use serde_json::{Map, Value};

/// Explicit execution device. CUDA requests never fall back to the CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Cuda(usize),
}

impl Device {
    pub fn parse(value: &str) -> Result<Self, TwoPortError> {
        match value {
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda(0)),
            _ => value
                .strip_prefix("cuda:")
                .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&n| n <= i32::MAX as usize)
                .map(Self::Cuda)
                .ok_or_else(|| {
                    TwoPortError::Rejected(
                        "device must be cpu, cuda or cuda:N (nonnegative device ordinal)".into(),
                    )
                }),
        }
    }

    pub fn name(self) -> String {
        match self {
            Self::Cpu => "cpu".into(),
            Self::Cuda(ordinal) => format!("cuda:{ordinal}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Float32,
    Float64,
}
impl Precision {
    pub fn name(self) -> &'static str {
        match self {
            Self::Float32 => "float32",
            Self::Float64 => "float64",
        }
    }
}

/// Both Python execution routes use identical arithmetic; `ScalarReference`
/// keeps its per-step cancellation and finiteness granularity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Execution {
    BatchedNative,
    ScalarReference,
}
impl Execution {
    pub fn name(self) -> &'static str {
        match self {
            Self::BatchedNative => "batched_native",
            Self::ScalarReference => "scalar_reference",
        }
    }
}

/// Opt-in kernel set: FP64 Yee kernels without interior CPML history traffic.
pub const LEAN_KERNELS: &str = "lean_v1";
/// Opt-in sampling mode: device-side energy reduction, incremental history.
pub const DEVICE_SAMPLING: &str = "device_energy_v1";

/// Effective settings, with the Python defaults applied.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub device: Device,
    pub excitation_ports: Vec<String>,
    pub precision: Precision,
    pub cpu_threads: usize,
    pub chunk_steps: usize,
    pub execution: Execution,
    pub throughput_only: bool,
    /// Opt-in `sampling = "device_energy_v1"`: the sampled E/H energies are
    /// reduced on the device and only new terminal-history rows are decoded.
    pub device_sampling: bool,
    /// Opt-in `kernels = "lean_v1"`: Yee kernels that skip the CPML history
    /// traffic of cells with identity CPML rows.
    pub lean_kernels: bool,
    pub max_wall_s: f64,
    pub memory_limit_bytes: f64,
    pub device_memory_limit_bytes: f64,
    pub source_min_relative: f64,
    pub output_dir: String,
    /// Original settings mapping with defaults written back, as Python records.
    pub effective: Value,
}

/// An admitted request. Borrowed views are compiled by [`super::construct`].
pub struct Admitted<'a> {
    pub compiled: &'a Value,
    pub cases: Vec<&'a Value>,
    pub reference_ohms: Vec<f64>,
    pub settings: Settings,
    pub frequencies: Vec<f64>,
    pub dt: f64,
    pub steps: usize,
    pub cells: [usize; 3],
    pub estimated_bytes: f64,
    /// Recorded exactly as supplied (Python requires only truthiness).
    pub design_revision: Value,
    pub compiler_version: Value,
}

fn positive(value: Option<&Value>, name: &str) -> Result<f64, TwoPortError> {
    match value.and_then(number) {
        Some(x) if x.is_finite() && x > 0. => Ok(x),
        _ => rejected(format!("{name} must be finite and positive")),
    }
}

/// Python `float(value)`: numbers only (booleans are not JSON numbers here).
fn number(value: &Value) -> Option<f64> {
    value.as_f64()
}

/// Python `type(value) is int` within `1..=maximum`.
fn bounded_int(
    settings: &Map<String, Value>,
    key: &str,
    default: u64,
    maximum: u64,
) -> Result<usize, TwoPortError> {
    let value = settings.get(key).map_or(Some(default), Value::as_u64);
    match value {
        Some(v) if (1..=maximum).contains(&v) && settings.get(key).is_none_or(|x| x.is_u64()) => {
            Ok(v as usize)
        }
        _ => rejected(format!("{key} must be an integer in 1..{maximum}")),
    }
}

fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64() != Some(0.),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

fn recorded(value: Option<&Value>, message: &str) -> Result<Value, TwoPortError> {
    match value {
        Some(v) if truthy(Some(v)) => Ok(v.clone()),
        _ => rejected(message),
    }
}

fn strictly_increasing_positive(values: &[f64]) -> bool {
    !values.is_empty()
        && values.iter().all(|x| x.is_finite() && *x > 0.)
        && values.windows(2).all(|w| w[0] < w[1])
}

fn floats(value: Option<&Value>) -> Option<Vec<f64>> {
    value?.as_array()?.iter().map(Value::as_f64).collect()
}

/// Declared surface monitor keys (`flux_surface.declared`).
fn declares_surface(case: &Value) -> bool {
    ["radiation_flux_box_m", "radiation_flux_boxes_m"]
        .iter()
        .any(|k| case.get(*k).is_some_and(|v| !v.is_null()))
}

/// Admit the compiled request. Mirrors `_admit` for the CPU Direct route and
/// rejects inputs the Rust port does not implement instead of ignoring them.
pub fn admit(compiled: &Value) -> Result<Admitted<'_>, TwoPortError> {
    let Some(object) = compiled.as_object() else {
        return rejected("A compiled two-port mapping is required");
    };
    let mut settings = match object.get("settings") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(s)) => s.clone(),
        Some(_) => return rejected("settings must be a mapping"),
    };
    let cases: Vec<&Value> = match object.get("cases").and_then(Value::as_array) {
        Some(c) if c.len() >= 2 => c.iter().collect(),
        _ => return rejected("At least two independent one-port cases are required"),
    };
    let expected: Vec<String> = (1..=cases.len()).map(|p| format!("P{p}")).collect();
    let selected = settings
        .get("excitation_ports")
        .cloned()
        .unwrap_or_else(|| serde_json::json!(expected));
    let ports: Vec<String> = match selected.as_array() {
        Some(a) if a.iter().all(Value::is_string) => {
            a.iter().map(|v| v.as_str().unwrap().to_string()).collect()
        }
        _ => Vec::new(),
    };
    if (ports != ["P1"] || cases.len() != 2) && ports != expected {
        return rejected("excitation_ports must be ['P1'] or every ordered port P1..PN");
    }
    settings.insert("excitation_ports".into(), serde_json::json!(ports));
    let surface = settings.get("surface_flux_diagnostic").cloned();
    if ports.len() == 1 && truthy(surface.as_ref()) {
        return rejected("The full-matrix surface balance requires every excitation");
    }
    let design_revision = recorded(
        object.get("design_revision"),
        "The design revision and compiler version must be recorded",
    )?;
    let compiler_version = recorded(
        object.get("compiler_version"),
        "The design revision and compiler version must be recorded",
    )?;
    let text = |key: &str, default: &str| {
        settings.get(key).map_or(Some(default.to_string()), |v| {
            v.as_str().map(str::to_string)
        })
    };
    let device = text("device", "cpu")
        .ok_or_else(|| TwoPortError::Rejected("device must be a string".into()))?;
    let device = Device::parse(&device)?;
    if let Some(probes) = object.get("line_mode_probes") {
        let valid = probes
            .as_array()
            .filter(|a| !a.is_empty() && a.len() <= cases.len())
            .ok_or_else(|| {
                TwoPortError::Rejected("Line-mode probe roster must name existing ports".into())
            })?;
        let mut seen = std::collections::BTreeSet::new();
        for probe in valid {
            let id = probe["port"].as_str().ok_or_else(|| {
                TwoPortError::Rejected("Line-mode port identity is missing".into())
            })?;
            if !expected.iter().any(|p| p == id) || !seen.insert(id) {
                return rejected("Line-mode port identity is absent or repeated");
            }
            if probe["axis"].as_u64().is_none_or(|a| a > 1)
                || probe["sign"].as_f64().is_none_or(|s| s != 1. && s != -1.)
                || [
                    "plane_offset_mm",
                    "probe_spacing_mm",
                    "width_mm",
                    "epsilon_effective_hint",
                    "margin_mm",
                ]
                .iter()
                .any(|k| probe[*k].as_f64().is_none_or(|v| !v.is_finite() || v <= 0.))
                || ["reference_z_mm", "signal_z_mm"]
                    .iter()
                    .any(|k| probe[*k].as_f64().is_none_or(|v| !v.is_finite()))
                || probe["plane_position_mm"].as_array().is_none_or(|a| {
                    a.len() != 3 || a.iter().any(|v| v.as_f64().is_none_or(|x| !x.is_finite()))
                })
            {
                return rejected("Line-mode probe geometry must be finite and complete");
            }
            if probe["plane_offset_mm"].as_f64().unwrap()
                <= probe["probe_spacing_mm"].as_f64().unwrap()
                || probe["reference_z_mm"] == probe["signal_z_mm"]
            {
                return rejected(
                    "Line-mode probe requires separated reference copper and an inward plane beyond its spacing",
                );
            }
        }
        // HARP-044: the CPU executor carries the same observer as a small
        // first-principles reference. It runs only when the compiled request
        // names `cpu` itself; an absent device defaults to the CPU elsewhere,
        // and that default must not become a line-mode CPU solve. The layout
        // compiler and worker still refuse line-mode on the CPU (board solves
        // stay on the GPU worker).
        if device == Device::Cpu && settings.get("device").and_then(Value::as_str) != Some("cpu") {
            return rejected(
                "Line-mode observation on the CPU requires an explicit device \"cpu\"; no CPU fallback",
            );
        }
    }
    let mode = text("mode", "direct");
    if mode.as_deref() != Some("direct") {
        return rejected("Two-port composition supports CPU/CUDA Direct only");
    }
    // Lift the budget only for the additive board route; existing standalone
    // callers retain their admission contract. Actual workers depend on DOFs.
    let board_layout = cases.iter().all(|case| {
        case["scene"]["provenance"]["source_schema"] == crate::layout_em::BOARD_INPUT_SCHEMA
    });
    let thread_limit = if board_layout {
        usize::MAX as u64
    } else if device == Device::Cpu {
        56
    } else {
        65536
    };
    let cpu_threads = bounded_int(&settings, "cpu_threads", 1, thread_limit)?;
    let chunk_steps = bounded_int(&settings, "chunk_steps", 64, 256)?;
    settings.insert("cpu_threads".into(), cpu_threads.into());
    settings.insert("chunk_steps".into(), chunk_steps.into());
    let execution = match settings
        .get("execution")
        .map_or(Some("batched_native"), Value::as_str)
    {
        Some("batched_native") => Execution::BatchedNative,
        Some("scalar_reference") => Execution::ScalarReference,
        _ => return rejected("execution must be batched_native or scalar_reference"),
    };
    if execution == Execution::ScalarReference && device != Device::Cpu {
        return rejected("scalar_reference is an explicit CPU oracle only");
    }
    let throughput_only = match settings.get("throughput_only") {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return rejected("throughput_only must be an explicit boolean"),
    };
    let device_sampling = match settings.get("sampling") {
        None => false,
        Some(mode) if mode == DEVICE_SAMPLING => {
            if !matches!(device, Device::Cuda(_)) {
                return rejected("sampling device_energy_v1 requires a CUDA device");
            }
            true
        }
        Some(_) => return rejected("sampling must be device_energy_v1"),
    };
    let lean_kernels = match settings.get("kernels") {
        None => false,
        Some(mode) if mode == LEAN_KERNELS && matches!(device, Device::Cuda(_)) => true,
        Some(_) => return rejected("kernels must be lean_v1 on a CUDA device"),
    };
    let precision = match settings.get("precision").and_then(Value::as_str) {
        Some("float32") => Precision::Float32,
        Some("float64") => Precision::Float64,
        _ => return rejected("Explicit float32 or float64 precision is required"),
    };
    if matches!(device, Device::Cuda(_)) && precision != Precision::Float64 {
        return Err(TwoPortError::Unsupported(
            "CUDA two-port execution requires precision='float64'".into(),
        ));
    }
    let max_wall_s = positive(settings.get("max_wall_s"), "max_wall_s")?;
    let memory = positive(settings.get("memory_limit_bytes"), "memory_limit_bytes")?;
    let floor = match settings.get("source_min_relative") {
        None => 1e-6,
        v => positive(v, "source_min_relative")?,
    };
    if floor >= 1. {
        return rejected("source_min_relative must be between zero and one");
    }
    let output_dir = match settings.get("output_dir").and_then(Value::as_str) {
        Some(s) if !s.is_empty() => s.to_string(),
        _ => return rejected("An explicit output_dir is required"),
    };
    let frequencies = floats(object.get("frequencies_hz")).unwrap_or_default();
    if !strictly_increasing_positive(&frequencies) {
        return rejected("Positive strictly increasing frequency samples are required");
    }
    let mut stripped = Vec::new();
    let mut reference_ohms = Vec::with_capacity(cases.len());
    let mut port_representation = None;
    let (mut dimensions, mut steps, mut dt0) = ([0usize; 3], 0usize, 0f64);
    for (index, case) in cases.iter().enumerate() {
        let scene = case
            .get("scene")
            .and_then(Value::as_object)
            .ok_or_else(|| TwoPortError::Rejected("Each case requires a scene mapping".into()))?;
        let port = match scene.get("ports").and_then(Value::as_array) {
            Some(p) if p.len() == 1 => &p[0],
            _ => return rejected("Each native view must declare exactly one aperture"),
        };
        let representation = port.get("representation").map_or(Some(LEGACY), Value::as_str);
        if representation != Some(LEGACY)
            && !(board_layout && representation == Some(crate::port_models::UNIFORM_E))
        {
            return rejected(
                "The passive terminal supports only the legacy current-profile aperture",
            );
        }
        if port_representation.is_some() && representation != port_representation {
            return rejected("All native views must use the same port representation");
        }
        port_representation = representation;
        let reference = positive(port.get("reference_ohm"), "reference_ohm")?;
        if !board_layout && reference != 50. {
            return rejected("Standalone two-port terminals must be exactly 50 ohms");
        }
        if port.get("deembed_m").and_then(Value::as_f64) != Some(0.) {
            return rejected("Each terminal requires zero deembedding");
        }
        reference_ohms.push(reference);
        let present = |k: &str| case.get(k).is_some_and(|v| !v.is_null());
        if present("auxiliary_fixture") || present("native_response") {
            return rejected(
                "Auxiliary fixtures and reduced/local responses are not planar two-port scenes",
            );
        }
        if present("finite_conductor") {
            return rejected(
                "Surface finite_conductor models are unsupported by this adapter; only resolved volume conductivity is admitted",
            );
        }
        if present("field_observer") || truthy(case.get("power_outputs")) {
            return rejected(
                "Two-port composition does not supply one-port field/power observer evidence",
            );
        }
        if case
            .get("qualification_surface_flux")
            .is_some_and(|v| !v.is_boolean())
        {
            return rejected("qualification_surface_flux must be an explicit boolean");
        }
        if case
            .get("native_cpml_storage")
            .is_some_and(|v| v.as_str() != Some("dense"))
        {
            return rejected("Two-port composition currently admits dense CPML only");
        }
        // Python honours these in its Evaluator; this CPU port does not
        // implement them and refuses rather than silently dropping them.
        for key in ["thin_conductor_edges", "auxiliary_cpml_axes"] {
            if present(key) {
                return Err(TwoPortError::Unsupported(format!(
                    "{key} is not ported to the Rust two-port route"
                )));
            }
        }
        if floats(scene.get("frequencies_hz")).as_deref() != Some(frequencies.as_slice()) {
            return rejected("Native view frequencies must match the compiled frequency axis");
        }
        let resource = case.get("resource");
        let dt = positive(resource.and_then(|r| r.get("dt_seconds")), "dt_seconds")?;
        let count = resource
            .and_then(|r| r.get("required_time_steps_per_forward"))
            .and_then(Value::as_f64)
            .filter(|c| c.is_finite() && c.fract() == 0. && *c > 0. && *c <= usize::MAX as f64)
            .ok_or_else(|| {
                TwoPortError::Rejected("A positive integer native step count is required".into())
            })? as usize;
        if frequencies[frequencies.len() - 1] * dt >= 0.5 {
            return rejected("Frequency samples reach or exceed the native Nyquist frequency");
        }
        let axes = scene
            .get("mesh")
            .and_then(|m| m.get("axes_m"))
            .ok_or_else(|| {
                TwoPortError::Rejected(
                    "Finite strictly increasing Cartesian axes are required".into(),
                )
            })?;
        let mut n = [0usize; 3];
        for (a, name) in ["x", "y", "z"].iter().enumerate() {
            let values = floats(axes.get(*name)).unwrap_or_default();
            if values.len() < 4
                || values.iter().any(|x| !x.is_finite())
                || values.windows(2).any(|w| w[1] <= w[0])
            {
                return rejected("Finite strictly increasing Cartesian axes are required");
            }
            n[a] = values.len() - 1;
        }
        if index == 0 {
            (dimensions, steps, dt0) = (n, count, dt);
        } else if n != dimensions || count != steps || dt != dt0 {
            return rejected("Both port views must use identical grid, time step and time window");
        }
        let mut view = scene.clone();
        view.remove("ports");
        view.remove("excitations");
        stripped.push(view);
    }
    for i in 1..cases.len() {
        if stripped[0] != stripped[i] || cases[0].get("candidate") != cases[i].get("candidate") {
            return rejected(
                "All port views must describe identical physical geometry and materials",
            );
        }
        if cases[0].get("finite_conductor") != cases[i].get("finite_conductor")
            || cases[0].get("settings") != cases[i].get("settings")
        {
            return rejected("All port views must use identical source and material settings");
        }
    }
    let id = |c: &Value| c["scene"]["ports"][0].get("id").cloned();
    if cases.len() == 2 && !board_layout {
        // Standalone two-port requests keep the original identity rule.
        if id(cases[0]) == id(cases[1]) {
            return rejected("The two independently driven port identities must differ");
        }
    } else {
        for (i, case) in cases.iter().enumerate() {
            if case["scene"]["ports"][0]["id"].as_str() != Some(expected[i].as_str()) {
                return rejected("Native port identities must be ordered P1..PN");
            }
        }
    }
    // `_surface_estimate`: the CPU loop has no monitor gather.
    match surface.as_ref() {
        None | Some(Value::Bool(false)) => {
            if cases
                .iter()
                .any(|c| truthy(c.get("qualification_surface_flux")) || declares_surface(c))
            {
                return rejected(
                    "Surface monitor declarations require surface_flux_diagnostic=True",
                );
            }
        }
        Some(Value::Bool(true)) => {
            return Err(TwoPortError::Unsupported(
                "Surface flux diagnostic requires CUDA batched_native; the Rust two-port executes CPU only".into(),
            ));
        }
        Some(_) => return rejected("surface_flux_diagnostic must be an explicit boolean"),
    }
    // Keep the actual signed native field-offset limit, independently of memory.
    crate::Layout::new(dimensions).map_err(|_| {
        TwoPortError::Rejected("Grid exceeds native signed field-offset storage".into())
    })?;
    let cells = dimensions
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| TwoPortError::Rejected("Grid cell count overflow".into()))?
        as f64;
    let n = cases.len() as f64;
    let conservative =
        2048. * cells + 24. * n * n * steps as f64 + 256. * n * n * frequencies.len() as f64;
    if !conservative.is_finite() {
        return rejected("Port allocation estimate overflow");
    }
    let declared = match object
        .get("estimates")
        .and_then(|e| e.get("host_peak_bytes"))
    {
        None | Some(Value::Null) => 0.,
        Some(v) => match v.as_f64() {
            Some(x) if x.is_finite() && x >= 0. => x.trunc(),
            _ => return rejected("host_peak_bytes estimate must be finite and nonnegative"),
        },
    };
    let estimated = conservative.max(declared);
    if estimated > memory {
        return rejected(format!(
            "Conservative host allocation estimate {estimated} bytes exceeds memory budget"
        ));
    }
    let device_budget = match settings.get("device_memory_limit_bytes") {
        None => 4. * 1024f64.powi(3),
        v => positive(v, "device_memory_limit_bytes")?,
    };
    settings.insert("device_memory_limit_bytes".into(), device_budget.into());
    if matches!(device, Device::Cuda(_)) && !cfg!(feature = "canonical-cuda") {
        return Err(TwoPortError::Unsupported(
            "CUDA two-port execution is unavailable in this build; enable feature canonical-cuda (no CPU fallback)".into(),
        ));
    }
    Ok(Admitted {
        compiled,
        cases,
        reference_ohms,
        settings: Settings {
            device,
            excitation_ports: ports,
            precision,
            cpu_threads,
            chunk_steps,
            execution,
            throughput_only,
            device_sampling,
            lean_kernels,
            max_wall_s,
            memory_limit_bytes: memory,
            device_memory_limit_bytes: device_budget,
            source_min_relative: floor,
            output_dir,
            effective: Value::Object(settings),
        },
        frequencies,
        dt: dt0,
        steps,
        cells: dimensions,
        estimated_bytes: estimated,
        design_revision,
        compiler_version,
    })
}
