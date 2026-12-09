//! Opt-in, independent CW field trajectory. S-parameter execution never calls
//! this module. Samples are physical, staggered Yee values, never interpolated.
use super::{
    Clock, Control, Device, FieldCoefficients, MultiTerminal, MultiTerminalConfig, Precision,
    RESISTANCE_OHM, Terminal, TwoPortError, admit, construct, rejected,
};
use crate::{Layout, prepare::ramped_cw_source};
use serde_json::{Value, json};
use std::{
    fs::OpenOptions,
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

pub const DATA_FILE: &str = "field_capture.bin";
pub const HEADER_FILE: &str = "field_capture.json";
pub const DEFAULT_MAX_CAPTURE_BYTES: usize = 512 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub struct CaptureSpec {
    pub height_mm: f64,
    pub component: String,
    pub frames: Option<usize>,
    pub every_steps: Option<usize>,
    pub window_mm: Option<[f64; 4]>,
    pub port: String,
    pub frequency_hz: f64,
    pub ramp_periods: f64,
    pub amplitude: f64,
    pub duration_seconds: f64,
    pub mesh_level: String,
    pub max_capture_bytes: usize,
}

fn object<'a>(
    value: &'a Value,
    allowed: &[&str],
    name: &str,
) -> Result<&'a serde_json::Map<String, Value>, TwoPortError> {
    let value = value
        .as_object()
        .ok_or_else(|| TwoPortError::Rejected(format!("{name} must be an object")))?;
    if value.keys().any(|key| !allowed.contains(&key.as_str())) {
        return rejected(format!("Unknown {name} field"));
    }
    Ok(value)
}
fn finite(value: &Value, name: &str) -> Result<f64, TwoPortError> {
    value
        .as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| TwoPortError::Rejected(format!("Finite {name} required")))
}
fn positive(value: &Value, name: &str) -> Result<f64, TwoPortError> {
    let n = finite(value, name)?;
    if n <= 0. {
        return rejected(format!("Positive {name} required"));
    }
    Ok(n)
}
fn count(value: &Value, name: &str) -> Result<usize, TwoPortError> {
    value
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| TwoPortError::Rejected(format!("Positive integer {name} required")))
}

fn port_index(port: &str) -> Option<usize> {
    let number = port.strip_prefix('P')?.parse::<usize>().ok()?;
    (number > 0 && port == format!("P{number}")).then(|| number - 1)
}

impl CaptureSpec {
    pub fn from_json(value: &Value, default_height_mm: f64) -> Result<Self, TwoPortError> {
        object(
            value,
            &[
                "plane",
                "component",
                "frames",
                "every_steps",
                "window_mm",
                "excitation",
                "mesh_level",
                "max_capture_bytes",
            ],
            "field_capture",
        )?;
        let mut height_mm = default_height_mm;
        if let Some(plane) = value.get("plane") {
            object(plane, &["axis", "height_mm"], "capture plane")?;
            if plane["axis"] != "z" {
                return rejected("Only the z capture plane is supported");
            }
            if let Some(height) = plane.get("height_mm") {
                height_mm = finite(height, "capture height_mm")?;
            }
        }
        if !height_mm.is_finite() {
            return rejected("Finite capture height required");
        }
        let component = value
            .get("component")
            .map_or(Some("ez"), Value::as_str)
            .unwrap_or("");
        if !matches!(component, "ex" | "ey" | "ez" | "hx" | "hy") {
            return rejected("Unsupported field capture component");
        }
        let frames = value
            .get("frames")
            .map(|v| count(v, "frames"))
            .transpose()?;
        let every_steps = value
            .get("every_steps")
            .map(|v| count(v, "every_steps"))
            .transpose()?;
        if frames.is_some() == every_steps.is_some() {
            return rejected("Specify exactly one of frames or every_steps");
        }
        let window_mm = if let Some(window) = value.get("window_mm") {
            let values = window.as_array().filter(|a| a.len() == 4).ok_or_else(|| {
                TwoPortError::Rejected("window_mm requires [xmin,xmax,ymin,ymax]".into())
            })?;
            let mut w = [0.; 4];
            for (target, v) in w.iter_mut().zip(values) {
                *target = finite(v, "window coordinate")?;
            }
            if w[0] >= w[1] || w[2] >= w[3] {
                return rejected("Capture window must have positive area");
            }
            Some(w)
        } else {
            None
        };
        let ex = &value["excitation"];
        object(
            ex,
            &[
                "port",
                "waveform",
                "frequency_hz",
                "ramp_periods",
                "amplitude",
                "duration_periods",
                "duration_ns",
            ],
            "capture excitation",
        )?;
        let port = ex["port"].as_str().unwrap_or("");
        if port_index(port).is_none() || ex["waveform"] != "cw" {
            return rejected("Capture requires cw excitation at an ordered port P1..PN");
        }
        let frequency_hz = positive(&ex["frequency_hz"], "capture frequency_hz")?;
        if !(1e6..=100e9).contains(&frequency_hz) {
            return rejected("Capture frequency_hz must be in 1e6..100e9");
        }
        let ramp_periods = positive(&ex["ramp_periods"], "ramp_periods")?;
        let amplitude = ex
            .get("amplitude")
            .map_or(Ok(1.), |v| finite(v, "amplitude"))?;
        if amplitude < 0. {
            return rejected("Capture amplitude must be nonnegative volts");
        }
        let duration_seconds = match (ex.get("duration_periods"), ex.get("duration_ns")) {
            (Some(v), None) => positive(v, "duration_periods")? / frequency_hz,
            (None, Some(v)) => positive(v, "duration_ns")? * 1e-9,
            _ => {
                return rejected(
                    "Specify exactly one capture duration: duration_periods or duration_ns",
                );
            }
        };
        if !duration_seconds.is_finite()
            || duration_seconds <= 0.
            || ramp_periods / frequency_hz > duration_seconds
        {
            return rejected("Capture duration must be finite and at least the turn-on ramp");
        }
        let mesh_level = value
            .get("mesh_level")
            .map_or(Some("half_step"), Value::as_str)
            .unwrap_or("");
        if !matches!(mesh_level, "base" | "half_step" | "boundary") {
            return rejected("Unknown capture mesh_level");
        }
        let max_capture_bytes = value
            .get("max_capture_bytes")
            .map_or(Ok(DEFAULT_MAX_CAPTURE_BYTES), |v| {
                count(v, "max_capture_bytes")
            })?;
        Ok(Self {
            height_mm,
            component: component.into(),
            frames,
            every_steps,
            window_mm,
            port: port.into(),
            frequency_hz,
            ramp_periods,
            amplitude,
            duration_seconds,
            mesh_level: mesh_level.into(),
            max_capture_bytes,
        })
    }
}

/// Immutable preflight, including the complete capture clock and byte bound.
#[derive(Clone, Debug)]
pub struct CapturePlan {
    spec: CaptureSpec,
    source: Value,
    native: Value,
    indices: Vec<usize>,
    electric: bool,
    steps: usize,
    frame_steps: Vec<usize>,
    header: Value,
}

impl CapturePlan {
    /// Immutable preflight metadata; execution retains its exact admitted shape.
    pub fn header(&self) -> &Value {
        &self.header
    }
}

/// Independent field output; only the compact metadata belongs in result.json.
#[derive(Debug)]
pub struct CaptureOutput {
    pub header: Value,
    pub frames: Vec<f32>,
}

impl CaptureOutput {
    pub fn metadata(&self) -> Value {
        json!({"schema":"metahz.field-capture-reference/1", "file":DATA_FILE,
            "header_file":HEADER_FILE, "shape":self.header["shape"], "dtype":"<f4",
            "data_bytes":self.header["data_bytes"], "peak_abs_value":self.header["peak_abs_value"],
            "units":self.header["units"], "mesh_level":self.header["mesh_level"],
            "z_mm":self.header["z_mm"], "dt_seconds":self.header["dt_seconds"]})
    }
    pub fn write(&self, directory: &Path) -> Result<Value, TwoPortError> {
        let io = |e: std::io::Error| TwoPortError::Io(e.to_string());
        let mut data = BufWriter::new(
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(directory.join(DATA_FILE))
                .map_err(io)?,
        );
        for sample in &self.frames {
            data.write_all(&sample.to_le_bytes()).map_err(io)?;
        }
        data.flush().map_err(io)?;
        data.get_ref().sync_all().map_err(io)?;
        let mut header = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(directory.join(HEADER_FILE))
            .map_err(io)?;
        serde_json::to_writer(&mut header, &self.header)
            .map_err(|e| TwoPortError::Io(e.to_string()))?;
        header.write_all(b"\n").map_err(io)?;
        header.sync_all().map_err(io)?;
        let mut metadata = self.metadata();
        metadata["header_bytes"] = json!(header.metadata().map_err(io)?.len());
        metadata["total_bytes"] =
            json!(self.frames.len() * 4 + header.metadata().map_err(io)?.len() as usize);
        Ok(metadata)
    }
}

fn coordinates(axis: &[f64], electric: bool, component: usize, dimension: usize) -> Vec<f64> {
    if electric == (component == dimension) {
        axis.windows(2)
            .map(|p| (p[0] + (p[1] - p[0]) * 0.5) * 1e3)
            .collect()
    } else if electric {
        axis[1..axis.len() - 1].iter().map(|v| v * 1e3).collect()
    } else {
        axis.iter().map(|v| v * 1e3).collect()
    }
}

pub fn preflight(compiled: &Value, spec: &CaptureSpec) -> Result<CapturePlan, TwoPortError> {
    // The typed API is public too: reject invalid directly constructed specs,
    // before range/step iterators or allocations can panic or silently empty.
    if ![
        spec.height_mm,
        spec.frequency_hz,
        spec.ramp_periods,
        spec.amplitude,
        spec.duration_seconds,
    ]
    .iter()
    .all(|v| v.is_finite())
        || !(1e6..=100e9).contains(&spec.frequency_hz)
        || spec.ramp_periods <= 0.
        || spec.amplitude < 0.
        || spec.duration_seconds <= 0.
        || spec.ramp_periods / spec.frequency_hz > spec.duration_seconds
        || spec.max_capture_bytes == 0
        || spec.frames.is_some() == spec.every_steps.is_some()
        || spec.frames == Some(0)
        || spec.every_steps == Some(0)
        || !matches!(spec.component.as_str(), "ex" | "ey" | "ez" | "hx" | "hy")
        || port_index(&spec.port).is_none()
        || !matches!(spec.mesh_level.as_str(), "base" | "half_step" | "boundary")
        || spec
            .window_mm
            .is_some_and(|w| w.iter().any(|v| !v.is_finite()) || w[0] >= w[1] || w[2] >= w[3])
    {
        return rejected("Invalid typed field capture specification");
    }
    let original = admit(compiled)?;
    if port_index(&spec.port).is_none_or(|index| index >= original.cases.len()) {
        return rejected("Capture excitation names a port absent from the compiled scene");
    }
    if original.cases[0]["scene"]["provenance"]["source_schema"]
        != crate::layout_em::BOARD_INPUT_SCHEMA
    {
        return rejected("Field capture is admitted only for metahz.layout-em-input/2");
    }
    let steps_float = (spec.duration_seconds / original.dt).ceil();
    if !steps_float.is_finite() || !(1. ..=2_000_000.).contains(&steps_float) {
        return rejected("Capture requires 1..2000000 time steps");
    }
    let steps = steps_float as usize;
    let frame_steps = if let Some(frames) = spec.frames {
        if frames > steps {
            return rejected("Capture frames cannot exceed time steps");
        }
        if frames == 1 {
            vec![steps]
        } else {
            // Include first and final completed step; integer spacing is unique.
            (0..frames)
                .map(|i| 1 + i * (steps - 1) / (frames - 1))
                .collect()
        }
    } else {
        let every = spec
            .every_steps
            .ok_or_else(|| TwoPortError::Rejected("Missing capture interval".into()))?;
        if every > steps {
            return rejected("every_steps exceeds capture duration");
        }
        (every..=steps).step_by(every).collect()
    };
    let electric = spec.component.starts_with('e');
    let component = match spec.component.as_bytes().get(1) {
        Some(b'x') => 0,
        Some(b'y') => 1,
        Some(b'z') => 2,
        _ => return rejected("Invalid capture component"),
    };
    let mut axes: [Vec<f64>; 3] = Default::default();
    for (axis, key) in axes.iter_mut().zip(["x", "y", "z"]) {
        *axis = original.cases[0]["scene"]["mesh"]["axes_m"][key]
            .as_array()
            .ok_or_else(|| TwoPortError::Rejected("Capture requires explicit mesh axes".into()))?
            .iter()
            .map(|v| finite(v, "mesh coordinate"))
            .collect::<Result<_, _>>()?;
    }
    let points: [Vec<f64>; 3] =
        core::array::from_fn(|a| coordinates(&axes[a], electric, component, a));
    if spec.height_mm < axes[2][0] * 1e3 || spec.height_mm > axes[2].last().unwrap() * 1e3 {
        return rejected("Capture height is outside the mesh");
    }
    let plane = points[2]
        .iter()
        .enumerate()
        .min_by(|(i, a), (j, b)| {
            (*a - spec.height_mm)
                .abs()
                .total_cmp(&(*b - spec.height_mm).abs())
                .then(i.cmp(j))
        })
        .map(|(i, _)| i)
        .ok_or_else(|| TwoPortError::Rejected("Empty capture plane".into()))?;
    let selected = |a: usize| {
        points[a]
            .iter()
            .enumerate()
            .filter(|(_, p)| {
                spec.window_mm
                    .is_none_or(|w| **p >= w[a * 2] && **p <= w[a * 2 + 1])
            })
            .map(|(i, &p)| (i, p))
            .collect::<Vec<_>>()
    };
    let (xs, ys) = (selected(0), selected(1));
    if xs.is_empty() || ys.is_empty() {
        return rejected("Capture window contains no Yee samples");
    }
    let bytes = frame_steps
        .len()
        .checked_mul(xs.len())
        .and_then(|n| n.checked_mul(ys.len()))
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| TwoPortError::Memory("Capture byte size overflow".into()))?;
    if bytes > spec.max_capture_bytes {
        return Err(TwoPortError::Memory(format!(
            "Capture requires {bytes} bytes, exceeding max_capture_bytes {} before propagation",
            spec.max_capture_bytes
        )));
    }
    let layout = Layout::new(original.cells)
        .map_err(|e| TwoPortError::Rejected(format!("Capture layout: {e:?}")))?;
    let dims = layout.dims(electric, component);
    let mut indices = Vec::with_capacity(xs.len() * ys.len());
    // Row-major [frame,y,x], x varies fastest even though native z varies fastest.
    for &(y, _) in &ys {
        for &(x, _) in &xs {
            indices.push(layout.offset(electric, component) + (x * dims[1] + y) * dims[2] + plane);
        }
    }
    let mut native = compiled.clone();
    for case in native["cases"]
        .as_array_mut()
        .ok_or_else(|| TwoPortError::Rejected("Capture cases missing".into()))?
    {
        case["resource"]["required_time_steps_per_forward"] = json!(steps);
    }
    native["settings"]["precision"] = json!("float64");
    // The normal conservative native allocation estimate is retained and must
    // fit alongside captured bytes, indices and physical scaling coefficients.
    let admitted = admit(&native)?;
    let extra_host = bytes
        .checked_add(
            indices
                .len()
                .checked_mul(16)
                .ok_or_else(|| TwoPortError::Memory("Capture index size overflow".into()))?,
        )
        .and_then(|n| n.checked_add(steps.checked_mul(8)?))
        .ok_or_else(|| TwoPortError::Memory("Capture host size overflow".into()))?;
    if admitted.estimated_bytes + extra_host as f64 > admitted.settings.memory_limit_bytes {
        return Err(TwoPortError::Memory(
            "Native trajectory plus capture buffers exceeds host memory budget".into(),
        ));
    }
    let dt = original.dt;
    let times: Vec<f64> = frame_steps
        .iter()
        .map(|&n| (n as f64 - if electric { 0. } else { 0.5 }) * dt)
        .collect();
    let source_at = |t: f64| {
        let fraction = (t * spec.frequency_hz / spec.ramp_periods).min(1.);
        let envelope = 0.5 * (1. - (core::f64::consts::PI * fraction).cos());
        spec.amplitude * envelope * (core::f64::consts::TAU * spec.frequency_hz * t).sin()
    };
    let mut header = json!({"schema":"metahz.field-capture/1", "file":DATA_FILE, "dtype":"<f4", "byte_order":"little", "order":"C", "shape":[frame_steps.len(),ys.len(),xs.len()], "axis_order":["frame","y","x"],
        "data_bytes":bytes,"component":spec.component,"units":if electric {"V/m"} else {"A/m"},
        "x_mm":xs.iter().map(|(_,p)|p).collect::<Vec<_>>(),"y_mm":ys.iter().map(|(_,p)|p).collect::<Vec<_>>(),"z_mm":points[2][plane],"requested_z_mm":spec.height_mm,"plane_index":plane,
        "yee_position":match spec.component.as_str() {"ex"=>"(x[i]+dx[i]/2,y[j+1],z[k+1])", "ey"=>"(x[i+1],y[j]+dy[j]/2,z[k+1])", "ez"=>"(x[i+1],y[j+1],z[k]+dz[k]/2)", "hx"=>"(x[i],y[j]+dy[j]/2,z[k]+dz[k]/2)", _=>"(x[i]+dx[i]/2,y[j],z[k]+dz[k]/2)"},
        "sampling":"uninterpolated physical Yee component after both 50-ohm terminal updates; coordinates are actual staggered sample positions",
        "field_time_convention":if electric {"E at completed_steps*dt"} else {"H at (completed_steps-0.5)*dt"}, "frame_steps":frame_steps,"times_seconds":times,"dt_seconds":dt,
        "source_at_frame_times_v":times.iter().map(|&t|source_at(t)).collect::<Vec<_>>(),
        "drive_sample_times_seconds":frame_steps.iter().map(|&n|(n as f64-0.5)*dt).collect::<Vec<_>>(),
        "mesh_level":spec.mesh_level,"cells_xyz":original.cells,"time_steps":steps,"requested_duration_seconds":spec.duration_seconds,"actual_duration_seconds":steps as f64*dt,
        "max_capture_bytes":spec.max_capture_bytes,"excitation":{"port":spec.port,"waveform":"cw","frequency_hz":spec.frequency_hz,"ramp_periods":spec.ramp_periods,"amplitude_v":spec.amplitude,"passive_port_resistance_ohm":RESISTANCE_OHM},
        "native_precision":"float64","output_rounding":"IEEE-754 binary32 round to nearest, ties to even","physical_qualified":false});
    let references: Vec<f64> = original
        .cases
        .iter()
        .map(|case| case["scene"]["ports"][0]["reference_ohm"].as_f64().unwrap())
        .collect();
    if references.len() != 2 || references.iter().any(|r| *r != RESISTANCE_OHM) {
        header["sampling"] = json!(
            "uninterpolated physical Yee component after all terminal updates; coordinates are actual staggered sample positions"
        );
        header["excitation"]
            .as_object_mut()
            .unwrap()
            .remove("passive_port_resistance_ohm");
        header["excitation"]["reference_ohms"] = json!(references);
    }
    Ok(CapturePlan {
        spec: spec.clone(),
        source: compiled.clone(),
        native,
        indices,
        electric,
        steps,
        frame_steps,
        header,
    })
}

pub fn run_capture(
    compiled: &Value,
    plan: &CapturePlan,
    mut control: Control<'_>,
) -> Result<CaptureOutput, TwoPortError> {
    // A whole-job caller may tighten the deadline after the independent S run.
    // Every physical, resource, source and mesh input remains bound verbatim.
    let mut bound = compiled.clone();
    let remaining = positive(
        &bound["settings"]["max_wall_s"],
        "remaining capture max_wall_s",
    )?;
    let original_wall = plan.source["settings"]["max_wall_s"].as_f64().unwrap_or(0.);
    bound["settings"]["max_wall_s"] = plan.source["settings"]["max_wall_s"].clone();
    if bound != plan.source || remaining > original_wall {
        return rejected("Capture plan no longer matches its compiled source");
    }
    let mut native = plan.native.clone();
    native["settings"]["max_wall_s"] = json!(remaining);
    let started = Instant::now();
    let admitted = admit(&native)?;
    let clock = Clock {
        started,
        deadline_s: admitted.settings.max_wall_s,
    };
    clock.check(&control)?;
    let problem = construct(&admitted)?;
    clock.check(&control)?;
    let samples = plan.header["data_bytes"].as_u64().unwrap() as usize / 4;
    let extra = samples * 4 + plan.indices.len() * 16 + plan.steps * 8;
    if problem.owned_bytes(Precision::Float64) as f64 + extra as f64
        > admitted.settings.memory_limit_bytes
    {
        return Err(TwoPortError::Memory(
            "Counted capture and trajectory buffers exceed host memory budget".into(),
        ));
    }
    let pulse = ramped_cw_source(
        plan.steps,
        problem.dt,
        plan.spec.amplitude,
        plan.spec.frequency_hz,
        plan.spec.ramp_periods,
    )
    .map_err(|e| TwoPortError::Rejected(format!("Capture waveform: {e:?}")))?;
    let owned = problem.coefficients::<f64>();
    let coefficients = FieldCoefficients {
        widths: &owned.widths,
        sh: &owned.sh,
        ie: &owned.ie,
        ca: &owned.ca,
        cb: &owned.cb,
        profiles: &owned.profiles,
        pec: &problem.mesh.pec,
    };
    let driven = port_index(&plan.spec.port)
        .ok_or_else(|| TwoPortError::Rejected("Invalid capture port".into()))?;
    let g: Vec<_> = problem.ports.iter().map(|p| p.g_native::<f64>()).collect();
    let terminals: Vec<_> = problem
        .ports
        .iter()
        .zip(&g)
        .map(|(port, g)| Terminal {
            indices: &port.indices,
            g,
        })
        .collect();
    let config = MultiTerminalConfig {
        layout: problem.mesh.layout,
        coefficients,
        dt: problem.dt,
        pulse: &pulse,
        resistances: &problem.reference_ohms,
        terminals: &terminals,
        driven,
        threads: admitted.settings.cpu_threads,
    };
    let modes = problem.uniform_terminals();
    let scales: Vec<f64> = plan
        .indices
        .iter()
        .map(|&i| {
            if plan.electric {
                problem.mesh.ie[i]
            } else {
                let b = problem.mesh.control(i, true);
                problem.mesh.sh[i] / ((b[1] - b[0]) * (b[3] - b[2]) * (b[5] - b[4]))
            }
        })
        .collect();
    let mut frames = Vec::new();
    frames
        .try_reserve_exact(samples)
        .map_err(|e| TwoPortError::Memory(format!("Capture allocation refused: {e}")))?;
    let mut log = Vec::new();
    let chunk = admitted.settings.chunk_steps;
    let mut header = plan.header.clone();
    match admitted.settings.device {
        Device::Cpu => {
            let mut executor = MultiTerminal::<f64>::new_with_modes(config, &modes)
                .map_err(|e| TwoPortError::Rejected(format!("Capture executor: {e:?}")))?;
            for &target in &plan.frame_steps {
                while executor.completed_steps() < target {
                    clock.check(&control)?;
                    executor
                        .advance(chunk.min(target - executor.completed_steps()))
                        .map_err(|e| {
                            TwoPortError::Arithmetic(format!("Capture propagation: {e:?}"))
                        })?;
                }
                let field = if plan.electric {
                    executor.electric()
                } else {
                    executor.magnetic()
                };
                for (&i, &scale) in plan.indices.iter().zip(&scales) {
                    frames.push(physical_sample(field[i], scale)?);
                }
                control.notify(&mut log, "field_capture", target as f64 / plan.steps as f64);
            }
            while executor.completed_steps() < plan.steps {
                clock.check(&control)?;
                executor
                    .advance(chunk.min(plan.steps - executor.completed_steps()))
                    .map_err(|e| TwoPortError::Arithmetic(format!("Capture propagation: {e:?}")))?;
            }
            if executor
                .states()
                .iter()
                .any(|state| state[4] != plan.steps as f64)
                || executor
                    .electric()
                    .iter()
                    .chain(executor.magnetic())
                    .any(|v| !v.is_finite())
            {
                return Err(TwoPortError::Arithmetic(
                    "Capture terminal counters or final fields invalid".into(),
                ));
            }
            header["executor"] = json!(super::EXECUTOR);
            if problem.ports.len() == 2 {
                header["completion"] = json!({"completed_steps":executor.completed_steps(),"passive_source_v":executor.states()[1-driven][3],"driven_source_v":executor.states()[driven][3]});
            } else {
                header["completion"] = json!({"completed_steps":executor.completed_steps(),"source_v":executor.states().iter().map(|state|state[3]).collect::<Vec<_>>()});
            }
        }
        Device::Cuda(ordinal) => {
            #[cfg(not(feature = "canonical-cuda"))]
            {
                let _ = ordinal;
                return Err(TwoPortError::Unsupported(
                    "CUDA capture requires canonical-cuda (no CPU fallback)".into(),
                ));
            }
            #[cfg(feature = "canonical-cuda")]
            {
                let required = super::estimated_device_bytes(&admitted)?
                    .checked_add(plan.indices.len() * 16 + 144)
                    .ok_or_else(|| TwoPortError::Memory("Capture device size overflow".into()))?;
                if required as f64 > admitted.settings.device_memory_limit_bytes {
                    return Err(TwoPortError::Memory(
                        "Capture exceeds native device budget".into(),
                    ));
                }
                let factory = super::cuda::FACTORY.get().ok_or_else(|| {
                    TwoPortError::Unsupported(
                        "CUDA capture provider is not registered (no CPU fallback)".into(),
                    )
                })?;
                let mut executor = factory(
                    config,
                    &modes,
                    ordinal,
                    admitted
                        .settings
                        .device_memory_limit_bytes
                        .min(usize::MAX as f64) as usize,
                )?;
                let outcome = (|| {
                    executor.prepare_capture(plan.electric, &plan.indices, &scales)?;
                    for &target in &plan.frame_steps {
                        while executor.completed_steps() < target {
                            clock.check(&control)?;
                            executor
                                .advance_capture(chunk.min(target - executor.completed_steps()))?;
                        }
                        let values =
                            executor.capture_values(plan.electric, &plan.indices, &scales)?;
                        if values.len() != plan.indices.len()
                            || values.iter().any(|v| !v.is_finite())
                        {
                            return Err(TwoPortError::Arithmetic(
                                "Invalid CUDA capture plane".into(),
                            ));
                        }
                        frames.extend(values);
                        control.notify(
                            &mut log,
                            "field_capture",
                            target as f64 / plan.steps as f64,
                        );
                    }
                    while executor.completed_steps() < plan.steps {
                        clock.check(&control)?;
                        executor
                            .advance_capture(chunk.min(plan.steps - executor.completed_steps()))?;
                    }
                    // Includes native finite-state scan and terminal counters,
                    // with no whole-field host readback on this trajectory.
                    if executor.completed_steps() != plan.steps {
                        return rejected("Incomplete CUDA capture trajectory");
                    }
                    Ok(())
                })();
                let receipt = executor.close().map_err(|e| {
                    TwoPortError::Io(format!(
                        "Capture explicit CUDA close failed: {e}; trajectory error: {:?}",
                        outcome.as_ref().err()
                    ))
                })?;
                outcome.map_err(|e| {
                    TwoPortError::Arithmetic(format!("{e}; capture CUDA cleanup: {receipt}"))
                })?;
                header["executor"] = json!(super::CUDA_EXECUTOR);
                header["cuda_receipt"] = receipt;
            }
        }
    }
    clock.check(&control)?;
    header["drive_at_capture_steps_v"] = json!(
        plan.frame_steps
            .iter()
            .map(|&n| pulse[n - 1])
            .collect::<Vec<_>>()
    );
    header["peak_abs_value"] = json!(frames.iter().map(|v| f64::from(v.abs())).fold(0., f64::max));
    header["elapsed_seconds"] = json!(started.elapsed().as_secs_f64());
    Ok(CaptureOutput { header, frames })
}

fn physical_sample(value: f64, scale: f64) -> Result<f32, TwoPortError> {
    let value = (value * scale) as f32;
    if !value.is_finite() {
        return Err(TwoPortError::Arithmetic(
            "Nonfinite captured physical field".into(),
        ));
    }
    Ok(value)
}
