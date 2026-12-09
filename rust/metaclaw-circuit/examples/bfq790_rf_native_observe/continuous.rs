//! Opt-in C1 reconstruction of native samples. No solve, projection or fitted slope.
use super::*;
use binary::{Mapping, Reader, Row};
use metaclaw_circuit::network::Element;
use std::collections::{BTreeMap, VecDeque};

const GRIDS: [usize; 3] = [1024, 2048, 4096];
const ROW_GATE: f64 = 1e-6;
const NYQUIST_GATE: f64 = 1e-8;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
pub enum Level {
    T512,
    T1024,
    T4096,
}
impl Level {
    fn step(self) -> f64 {
        PERIOD
            / match self {
                Self::T512 => 512.,
                Self::T1024 => 1024.,
                Self::T4096 => 4096.,
            }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary_version: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_observation_window_cycles: Option<[u16; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(rename = "native_TSTOP_cycles")]
    pub native_tstop_cycles: Option<f64>,
    pub reference_identity: String,
    pub native: Contract,
    pub level: Level,
    pub window_periods: usize,
    pub phase_grids: Vec<usize>,
    pub prior_observation: PathBuf,
    pub saved_source_fence: PathBuf,
    pub native_deck: PathBuf,
    pub native_owner: PathBuf,
    pub observer_owner: PathBuf,
    pub original_controller_owner: PathBuf,
    pub adjacent_c1: Option<PathBuf>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
enum Boundary {
    NativeExactV1,
    ReconstructionResidualV2,
    GuardTailResidualV3,
    GuardTailBalancedV4,
}
impl Boundary {
    fn result_schema(self) -> &'static str {
        match self {
            Self::NativeExactV1 => "metaclaw.bfq790-native-C1-finite-result/1",
            Self::ReconstructionResidualV2 => "metaclaw.bfq790-native-C1-finite-result/2",
            Self::GuardTailResidualV3 => "metaclaw.bfq790-native-C1-finite-result/3",
            Self::GuardTailBalancedV4 => "metaclaw.bfq790-native-C1-finite-result/4",
        }
    }
    fn guarded(self) -> bool {
        matches!(self, Self::GuardTailResidualV3 | Self::GuardTailBalancedV4)
    }
    fn version(self) -> u8 {
        match self {
            Self::NativeExactV1 => 1,
            Self::ReconstructionResidualV2 => 2,
            Self::GuardTailResidualV3 => 3,
            Self::GuardTailBalancedV4 => 4,
        }
    }
}
impl Request {
    fn boundary(&self) -> Result<Boundary> {
        match (self.schema.as_str(), self.boundary_version) {
            ("metaclaw.bfq790-native-C1-finite-reference/1", None) => Ok(Boundary::NativeExactV1),
            ("metaclaw.bfq790-native-C1-finite-reference/2", Some(2)) => {
                Ok(Boundary::ReconstructionResidualV2)
            }
            ("metaclaw.bfq790-native-C1-finite-reference/3", Some(3)) => {
                Ok(Boundary::GuardTailResidualV3)
            }
            ("metaclaw.bfq790-native-C1-finite-reference/4", Some(4)) => {
                Ok(Boundary::GuardTailBalancedV4)
            }
            _ => Err(invalid("exact C1 request schema/boundary version")),
        }
    }
    fn validate(&self) -> Result<()> {
        let boundary = self.boundary()?;
        need(
            self.reference_identity == "ng44-XF-history-reference-v1"
                && self.window_periods == 2
                && self.phase_grids == GRIDS,
            "closed saved C1 source/window/grids",
        )?;
        if boundary.guarded() {
            need(
                self.native.guarded()
                    && self.native.balanced() == (boundary == Boundary::GuardTailBalancedV4)
                    && self.level == Level::T4096
                    && self.fixed_observation_window_cycles == Some([126, 128])
                    && self.native_tstop_cycles == Some(128.25)
                    && self.adjacent_c1.is_some(),
                "closed guard-tail fixed window/native trace/level/cross-profile context",
            )?;
        } else {
            need(
                self.native.case_id == "format_cost_pilot"
                    && !self.native.guarded()
                    && matches!(self.level, Level::T512 | Level::T1024)
                    && self.fixed_observation_window_cycles.is_none()
                    && self.native_tstop_cycles.is_none()
                    && (self.level == Level::T512) == self.adjacent_c1.is_none(),
                "closed saved C1 case/level/window/grids/adjacent roster",
            )?;
        }
        self.native.controls()?;
        Ok(())
    }
}

/// This module deliberately imports no Network, DaeModel, source or RHS type.
/// Its entire input is independently accepted native coordinates and time.
mod curve {
    use super::{Result, need};

    #[derive(Clone)]
    pub struct Knot {
        pub index: usize,
        pub time: f64,
        pub state: [f64; 35],
    }
    pub struct Curve {
        pub knots: Vec<Knot>,
        slopes: Vec<[f64; 35]>,
    }
    pub struct Sample {
        pub state: [f64; 35],
        pub derivative: [f64; 35],
        pub indices: [usize; 2],
        pub fraction: f64,
    }
    fn slope(t: [f64; 3], y: [f64; 3], at: f64) -> f64 {
        let mut sum = 0.;
        let mut correction = 0.;
        for i in 0..3 {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            let value = (y[i] - y[1]) * (2. * at - t[j] - t[k]) / ((t[i] - t[j]) * (t[i] - t[k]));
            let v = value - correction;
            let next = sum + v;
            correction = (next - sum) - v;
            sum = next;
        }
        sum
    }
    impl Curve {
        pub fn from_native(knots: Vec<Knot>) -> Result<Self> {
            need(knots.len() >= 4, "four native interpolation knots")?;
            for (i, k) in knots.iter().enumerate() {
                need(
                    k.time.is_finite() && k.state.iter().all(|x| x.is_finite()),
                    "finite native knots",
                )?;
                if i > 0 {
                    need(
                        k.index == knots[i - 1].index + 1 && k.time > knots[i - 1].time,
                        "consecutive native indices and strictly increasing accepted times",
                    )?;
                }
            }
            let slopes = (0..knots.len())
                .map(|i| {
                    let lo = i.saturating_sub(1).min(knots.len() - 3);
                    std::array::from_fn(|row| {
                        slope(
                            std::array::from_fn(|j| knots[lo + j].time),
                            std::array::from_fn(|j| knots[lo + j].state[row]),
                            knots[i].time,
                        )
                    })
                })
                .collect::<Vec<_>>();
            need(
                slopes.iter().flatten().all(|x| x.is_finite()),
                "finite native-only quadratic slopes",
            )?;
            Ok(Self { knots, slopes })
        }
        pub fn sample(&self, time: f64) -> Result<Sample> {
            need(
                time.is_finite()
                    && time >= self.knots[0].time
                    && time <= self.knots.last().unwrap().time,
                "bounded C1 interpolation, no extrapolation",
            )?;
            let hi = self
                .knots
                .partition_point(|k| k.time <= time)
                .clamp(1, self.knots.len() - 1);
            let lo = hi - 1;
            for i in [lo, hi] {
                if time == self.knots[i].time {
                    return Ok(Sample {
                        state: self.knots[i].state,
                        derivative: self.slopes[i],
                        indices: [self.knots[lo].index, self.knots[hi].index],
                        fraction: if i == lo { 0. } else { 1. },
                    });
                }
            }
            let h = self.knots[hi].time - self.knots[lo].time;
            let u = (time - self.knots[lo].time) / h;
            let state = std::array::from_fn(|i| {
                let delta = self.knots[hi].state[i] - self.knots[lo].state[i];
                self.knots[lo].state[i]
                    + (3. * u * u - 2. * u * u * u) * delta
                    + (u * u * u - 2. * u * u + u) * h * self.slopes[lo][i]
                    + (u * u * u - u * u) * h * self.slopes[hi][i]
            });
            let derivative = std::array::from_fn(|i| {
                let delta = self.knots[hi].state[i] - self.knots[lo].state[i];
                6. * u * (1. - u) / h * delta
                    + (3. * u * u - 4. * u + 1.) * self.slopes[lo][i]
                    + (3. * u * u - 2. * u) * self.slopes[hi][i]
            });
            need(
                state.iter().chain(&derivative).all(|x| x.is_finite()),
                "finite C1 state and exact polynomial derivative",
            )?;
            Ok(Sample {
                state,
                derivative,
                indices: [self.knots[lo].index, self.knots[hi].index],
                fraction: u,
            })
        }
    }
}

fn prior_result(path: &Path) -> Result<Value> {
    let meta = fs::symlink_metadata(path).map_err(io)?;
    need(
        path.is_absolute() && meta.is_file() && !meta.file_type().is_symlink(),
        "absolute regular saved result role",
    )?;
    role_json::read(path, role_json::Role::Result)
}
fn prior_flags(v: &Value, boundary: Boundary) -> Result<()> {
    need(
        v["schema"]
            == if boundary == Boundary::GuardTailBalancedV4 {
                "metaclaw.bfq790-native-rf-observation-result/4"
            } else if boundary == Boundary::GuardTailResidualV3 {
                "metaclaw.bfq790-native-rf-observation-result/3"
            } else {
                "metaclaw.bfq790-native-rf-observation-result/2"
            }
            && v["observation_complete"] == true
            && v["native_qualified"] == false
            && v["physical_qualified"] == false
            && v["silicon_qualified"] == false
            && v["native_Qhistory_exported"] == false
            && v.get("scientific_qualified").is_none_or(|v| v == false)
            && v["observation"]["ordinary_solver_success"] == false
            && v["observation"]["full_reference_qualified"] == false,
        "saved diagnostic flags; no promoted science/ordinary success",
    )?;
    Ok(())
}
fn original_six(v: &Value) -> Result<()> {
    let rows = v.as_array().ok_or(Error::Dimension)?;
    need(
        rows.len() == 6,
        "all original six reconstruction records, including linear diagnostics",
    )?;
    for (i, row) in rows.iter().enumerate() {
        need(
            row["samples"] == GRIDS[i / 2]
                && row["interpolation"]
                    == if i.is_multiple_of(2) {
                        "linear"
                    } else {
                        "cubic_hermite_from_local_quadratics"
                    }
                && row["all_rows_scaled_residual_le_1e_6"].is_boolean()
                && row["Nyquist_envelope_below_one_percent_residual_gate"].is_boolean(),
            "exact ordered original grid/interpolation/flag identities",
        )?;
    }
    Ok(())
}
fn adjacent_flags(v: &Value, expected_source: &Value, boundary: Boundary) -> Result<()> {
    let expected_boundary = if boundary.guarded() {
        Boundary::ReconstructionResidualV2
    } else {
        boundary
    };
    need(
        v["schema"] == expected_boundary.result_schema()
            && (expected_boundary != Boundary::ReconstructionResidualV2
                || v["boundary_version"] == 2)
            && v["observation_complete"] == true
            && v["physical_qualified"] == false
            && v["native_qualified"] == false
            && v["scientific_qualified"] == false
            && v["ordinary_solver_success"] == false
            && v["usable_main_reference"] == false
            && v["original6_decision_unchanged"] == true
            && v["source_binding"] == *expected_source
            && v["level"] == if boundary.guarded() { "T1024" } else { "T512" },
        "exact adjacent C1 source/identity/query-only flags",
    )?;
    let request: Request =
        serde_json::from_value(v["request"].clone()).map_err(|e| invalid(&e.to_string()))?;
    request.validate()?;
    need(
        request.level
            == if boundary.guarded() {
                Level::T1024
            } else {
                Level::T512
            }
            && request.boundary()? == expected_boundary,
        "adjacent request coarse level and identical boundary version",
    )?;
    let grids = v["grids"].as_array().ok_or(Error::Dimension)?;
    need(
        grids.len() == 3 && grids.iter().zip(GRIDS).all(|(g, n)| g["samples"] == n),
        "all3 exact adjacent grids",
    )?;
    Ok(())
}
fn owner(path: &Path, native: bool, boundary: Boundary) -> Result<()> {
    let v = read(path)?;
    need(
        v["accepted"] == true
            && v["forced"] == false
            && v["exit"] == 0
            && v["error"].is_null()
            && v["terminal"]["active_processes"] == 0
            && v["terminal"]["terminated_by_limit"] == 0
            && v["timer_joined_before_Job_close"] == true
            && v["original"]["created_suspended"] == true
            && v["original"]["assigned_before_resume"] == true,
        "actual independently closed saved phase owner",
    )?;
    let seconds = number(&v["phase_seconds"])?;
    let cap = number(&v["cap_s"])?;
    need(
        seconds > 0.
            && seconds <= cap
            && cap
                <= if boundary.guarded() {
                    if native { 150. } else { 1400. }
                } else if native {
                    20.
                } else {
                    240.
                },
        "saved owner original phase budget",
    )?;
    Ok(())
}
fn number(v: &Value) -> Result<f64> {
    let v = v.as_f64().ok_or(Error::NonFinite)?;
    need(v.is_finite(), "finite saved observation")?;
    Ok(v)
}
fn vector(v: &Value, n: usize) -> Result<Vec<f64>> {
    let a = v.as_array().ok_or(Error::Dimension)?;
    need(a.len() == n, "complete saved observation vector")?;
    a.iter().map(number).collect()
}
fn waves(v: &Value, n: usize) -> Result<Vec<Vec<f64>>> {
    let a = v.as_array().ok_or(Error::Dimension)?;
    need(a.len() == 35, "all35 saved observation rows")?;
    a.iter().map(|a| vector(a, n)).collect()
}
fn update_max(target: &mut [f64; 35], values: &[f64]) -> Result<()> {
    need(values.len() == 35, "complete physical residual")?;
    for (a, b) in target.iter_mut().zip(values) {
        need(b.is_finite(), "finite physical residual")?;
        *a = a.max(b.abs());
    }
    Ok(())
}
fn triangle_bounds(
    continuous: &[f64; 35],
    direct: &[f64; 35],
    error: &[f64; 35],
    scales: &[f64],
) -> Result<Vec<f64>> {
    need(scales.len() == 35, "all35 triangle scales")?;
    (0..35)
        .map(|i| {
            need(
                scales[i].is_finite()
                    && scales[i] > 0.
                    && [continuous[i], direct[i], error[i]]
                        .iter()
                        .all(|v| v.is_finite() && *v >= 0.),
                "positive finite triangle operands",
            )?;
            Ok((continuous[i].max(direct[i]) + error[i]) / scales[i])
        })
        .collect()
}
fn dae_residual(
    model: &dyn DaeModel,
    x: &[f64],
    dx: &[f64],
    source: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let j = model
        .analytic_jacobian(x)?
        .ok_or_else(|| invalid("canonical analytic charge derivative required"))?;
    let cdx = metaclaw_circuit::derivatives::apply_entries(&j, dx)?.charge;
    let mut f = vec![0.; model.dimension()];
    model.current(x, &mut f)?;
    need(
        f.len() == cdx.len() && f.len() == source.len(),
        "physical residual dimensions",
    )?;
    let residual = f
        .iter()
        .zip(&cdx)
        .zip(source)
        .map(|((f, q), s)| q + f - s)
        .collect::<Vec<_>>();
    metaclaw_circuit::finite(&residual)?;
    Ok((residual, cdx))
}

struct Point {
    sample: curve::Sample,
    residual: Vec<f64>,
    cdx: Vec<f64>,
    powers: BTreeMap<String, f64>,
    core_boundary: f64,
    heat: f64,
    source_interpolation_error_v: f64,
}
fn reconstructed_source(value: f64, time: f64, boundary: Boundary) -> Result<(f64, f64)> {
    let known = PEAK * (std::f64::consts::TAU * F * time).cos();
    let error = (value - known).abs();
    need(
        value.is_finite() && time.is_finite() && error.is_finite(),
        "finite reconstructed source coordinate",
    )?;
    if boundary == Boundary::NativeExactV1 {
        // Historical /1 meaning stays strict, including its retained failed case.
        source_readback(value, time, 25.)?;
    }
    // /2 keeps this error in row34 with the same independently known source RHS.
    // No source-coordinate projection, fitted slope or changed native tolerance.
    Ok((known, error))
}
fn point(curve: &curve::Curve, b: &Bound, time: f64, boundary: Boundary) -> Result<Point> {
    let sample = curve.sample(time)?;
    let x = &sample.state;
    let dx = &sample.derivative;
    let (known_source, source_interpolation_error_v) = reconstructed_source(x[14], time, boundary)?;
    let mut source = b.voltage.dc_source.clone();
    source[b.voltage.rf_source_equation] = known_source;
    let (residual, cdx) = dae_residual(&b.voltage.network, x, dx, &source)?;
    let limits = b.voltage.network.operating_limits(x, dx)?;
    need(
        limits.len() == 1 && limits.iter().all(|p| p.within_model_domain),
        "off-knot full-state/derivative operating limits",
    )?;
    let powers = b
        .voltage
        .branch_power_readback(x, dx)?
        .into_iter()
        .map(|p| (p.name, p.absorbed_power_w))
        .collect::<BTreeMap<_, _>>();
    need(powers.len() == 22, "all22 physical branch powers")?;
    let index = b.voltage.package.device_element;
    let Element::StandardVbic {
        terminals,
        parameters,
        ambient_temperature_k,
    } = &b.voltage.network.elements[index]
    else {
        return Err(invalid("original core identity"));
    };
    let range = b.voltage.network.internal_state_range(index)?;
    let core = parameters.evaluate_slices(
        terminals.map(|i| i.map_or(0., |i| x[i])),
        &x[range.clone()],
        *ambient_temperature_k,
    )?;
    let local_dx = terminals
        .iter()
        .map(|i| i.map_or(0., |i| dx[i]))
        .chain(range.map(|i| dx[i]))
        .collect::<Vec<_>>();
    let core_boundary = (0..4)
        .map(|i| {
            let current = core.current[i]
                + core.charge_jacobian[i]
                    .iter()
                    .zip(&local_dx)
                    .map(|(c, d)| c * d)
                    .sum::<f64>();
            terminals[i].map_or(0., |i| x[i]) * current
        })
        .sum::<f64>();
    metaclaw_circuit::finite(&[core_boundary, core.dissipated_power_w])?;
    Ok(Point {
        sample,
        residual,
        cdx,
        powers,
        core_boundary,
        heat: core.dissipated_power_w,
        source_interpolation_error_v,
    })
}

fn mixed(a: f64, b: f64, absolute: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= absolute + 0.001 * a.abs().max(b.abs())
}
fn power_close(a: f64, b: f64) -> bool {
    mixed(a, b, 1e-12) && (!(a > 1e-9 || b > 1e-9) || (a - b).abs() <= 0.001 * a.abs().max(b.abs()))
}
fn state_absolute(i: usize) -> f64 {
    if i == 29 {
        1e-8
    } else if i < 15 || (20..27).contains(&i) {
        1e-10
    } else {
        1e-12
    }
}
fn saved_lineage(c: &Request) -> Result<Value> {
    let record = read(&c.saved_source_fence)?;
    need(
        record["schema"] == "metaclaw.ng44-private-XF-source-fence/1",
        "actual closed saved source fence",
    )?;
    let records = record["files"].as_array().ok_or(Error::Dimension)?;
    need(
        records.len() > 250 && records.len() < 4096 && record["count"] == records.len(),
        "complete typed source roster",
    )?;
    let owner = read(&c.native_owner)?;
    let command = owner["command"].as_array().ok_or(Error::Dimension)?;
    need(
        command.len() == 4
            && command[1] == "-n"
            && command[2] == "-b"
            && command[3] == c.native_deck.to_string_lossy().as_ref(),
        "exact original native command/deck",
    )?;
    let executable = PathBuf::from(command[0].as_str().ok_or(Error::Dimension)?);
    need(
        executable
            .file_name()
            .is_some_and(|n| n == "ng44-XF-history-reference-v1.exe"),
        "private corrected reference role",
    )?;
    let paths = [
        &c.native_deck,
        &c.native.rf_spec,
        &c.native.public_request,
        &c.native.binding,
        &c.native.native_model108,
        &executable,
    ];
    let frozen_root = c
        .saved_source_fence
        .parent()
        .ok_or(Error::Dimension)?
        .join("frozen");
    let mut proof = Vec::new();
    for path in paths {
        let matches = records
            .iter()
            .filter(|r| r["path"] == path.to_string_lossy().as_ref())
            .collect::<Vec<_>>();
        need(
            matches.len() == 1,
            "single exact native/source role in saved fence",
        )?;
        let row = matches[0];
        let frozen = PathBuf::from(row["frozen"].as_str().ok_or(Error::Dimension)?);
        let bytes = row["bytes"].as_u64().ok_or(Error::Dimension)?;
        need(
            path.is_absolute()
                && frozen.is_absolute()
                && frozen.starts_with(&frozen_root)
                && !frozen
                    .components()
                    .any(|p| p == std::path::Component::ParentDir)
                && bytes > 0
                && bytes <= 128 << 20,
            "contained bounded frozen data role",
        )?;
        for p in [path, &frozen] {
            let m = fs::symlink_metadata(p).map_err(io)?;
            need(
                m.is_file() && !m.file_type().is_symlink() && m.len() == bytes,
                "regular exact saved extent",
            )?;
        }
        need(
            fs::read(path).map_err(io)? == fs::read(&frozen).map_err(io)?,
            "direct saved source/binary bytes",
        )?;
        proof.push(json!({"path":path,"frozen":frozen,"bytes":bytes,"direct_bytes_equal":true}));
    }
    let deck = fs::read_to_string(&c.native_deck).map_err(io)?;
    let time = deck
        .lines()
        .filter(|s| s.starts_with("tran "))
        .collect::<Vec<_>>();
    need(time.len() == 1, "one explicit native time declaration")?;
    let words = time[0].split_whitespace().collect::<Vec<_>>();
    need(
        words.len() == 5 && words[3] == "0",
        "exact no-UIC time syntax",
    )?;
    let scalar = |s: &str| -> Result<f64> {
        let x = s
            .parse::<f64>()
            .map_err(|_| invalid("native time scalar"))?;
        need(
            x.is_finite() && x > 0.,
            "finite positive native time literal",
        )?;
        Ok(x)
    };
    if c.boundary()?.guarded() {
        c.native.validate_guarded_deck(&deck)?;
    } else {
        need(
            scalar(words[1])? == PERIOD / 512.
                && scalar(words[2])? == 128. * PERIOD
                && scalar(words[4])? == c.level.step(),
            "source-bound actual h roster",
        )?;
    }
    Ok(
        json!({"roles":proof,"original_native_command":command,"time_declaration":time[0],
        "private_reference_only":true,"new_launch_authorized":false}),
    )
}
fn read_curve(c: &Request, stop: f64) -> Result<(curve::Curve, VecDeque<Row>, Mapping, Value)> {
    let mut reader = Reader::open(&c.native.native_raw, c.native.maximum_raw_bytes)?;
    let mapping = Mapping::new(&reader.columns)?;
    let mut tail = VecDeque::new();
    let start = stop - 2. * PERIOD;
    let trace_stop = c.native.controls()?.0;
    let mut previous = None;
    let mut max_step = 0_f64;
    let mut raw_source_max_error_v = 0_f64;
    while let Some(row) = reader.next()? {
        let t = row.values[0];
        if let Some(last) = previous {
            need(t > last, "ordered accepted raw times")?;
            max_step = max_step.max(t - last);
        } else {
            need(t == 0., "original own-OP time0")?;
        }
        raw_source_max_error_v = raw_source_max_error_v.max(source_readback(
            mapping.x(&row)[14],
            t,
            row.values[mapping.temp],
        )?);
        previous = Some(t);
        tail.push_back(row);
        while tail.len() > 4 && tail[2].values[0] < start {
            tail.pop_front();
        }
        let bytes = tail
            .len()
            .checked_mul(
                2 * std::mem::size_of::<Row>()
                    + 4 * std::mem::size_of::<curve::Knot>()
                    + 2 * 35 * 8,
            )
            .ok_or(Error::Budget)?;
        need(
            bytes <= c.native.maximum_tail_bytes,
            "inclusive curve/tail/slopes allocation preflight",
        )?;
    }
    need(
        previous.is_some_and(|t| (t - trace_stop).abs() <= 1e-15 + 2e-12 * trace_stop.abs())
            && max_step <= c.level.step() * (1. + 1e-8) + 1e-18,
        "actual tightened maxstep/TSTOP",
    )?;
    let knots = tail
        .iter()
        .map(|r| curve::Knot {
            index: r.index,
            time: r.values[0],
            state: mapping.x(r),
        })
        .collect();
    let curve = curve::Curve::from_native(knots)?;
    let evidence = json!({"raw_points":reader.points,"complete_raw_read":reader.read==reader.points,
        "raw_bytes":reader.bytes,"actual_max_step_s":max_step,"tail_rows":tail.len(),
        "reference_start":start,"reference_end":stop,"native_trace_end":trace_stop,"native_source_phase_all_rows":true,
        "actual_raw_source_max_error_V":raw_source_max_error_v,"unchanged_native_source_gate_V":1e-12 + 1e-9 * PEAK,
        "slope_inputs":"accepted native times/values only; no model or RHS access"});
    Ok((curve, tail, mapping, evidence))
}

fn history(tail: &VecDeque<Row>, map: &Mapping, b: &Bound, window: (f64, f64)) -> Result<Value> {
    let (start, stop) = window;
    let mut rows = Vec::new();
    let caps = ["CCSPAR", "CBEPCK", "CBCPCK", "CCEPCK", "CBL", "Cin", "Cout"];
    let mut passed = true;
    for (element_index, element) in b.voltage.network.elements.iter().enumerate() {
        let name = &b.voltage.package.branch_names[element_index];
        let (positive, negative, coefficient, branch, cap) = match element {
            Element::Inductor {
                positive,
                negative,
                henries,
                ..
            } => (
                *positive,
                *negative,
                *henries,
                Some(b.voltage.network.internal_state_range(element_index)?.start),
                None,
            ),
            Element::Capacitor {
                positive,
                negative,
                farads,
            } => (
                *positive,
                *negative,
                *farads,
                None,
                Some(
                    caps.iter()
                        .position(|n| *n == name.as_str())
                        .ok_or(Error::Dimension)?,
                ),
            ),
            _ => continue,
        };
        let mut maximum = 0_f64;
        let mut maximum_ratio = 0_f64;
        let mut position = 0;
        let mut samples = 0;
        for i in 2..tail.len() {
            if tail[i].values[0] < start || tail[i].values[0] > stop {
                continue;
            }
            let h = tail[i].values[0] - tail[i - 1].values[0];
            let k = tail[i - 1].values[0] - tail[i - 2].values[0];
            let aa = (2. * h + k) / (h * (h + k));
            let cc = h / (k * (h + k));
            let states = [map.x(&tail[i]), map.x(&tail[i - 1]), map.x(&tail[i - 2])];
            let values = states.map(|x| {
                branch.map_or_else(
                    || positive.map_or(0., |j| x[j]) - negative.map_or(0., |j| x[j]),
                    |j| x[j],
                )
            });
            let derivative = aa * (values[0] - values[1]) - cc * (values[1] - values[2]);
            let round = coefficient
                * (aa.abs() * (values[0].abs().max(values[1].abs()))
                    + cc.abs() * (values[1].abs().max(values[2].abs())))
                * 8.
                * f64::EPSILON;
            let (error, bound) = if let Some(j) = branch {
                let Element::Inductor { series_ohms, .. } = element else {
                    unreachable!()
                };
                let vp = positive.map_or(0., |j| states[0][j]);
                let vn = negative.map_or(0., |j| states[0][j]);
                let error = (coefficient * derivative + series_ohms * states[0][j] - vp + vn).abs();
                (error, 1e-12 + 1e-10 * vp.abs().max(vn.abs()) + round)
            } else {
                let actual = tail[i].values[map.caps[cap.unwrap()]];
                let expected = coefficient * derivative;
                (
                    (actual - expected).abs(),
                    1e-14 + 1e-10 * actual.abs().max(expected.abs()) + round,
                )
            };
            need(
                error.is_finite() && bound.is_finite() && bound > 0.,
                "finite independent native history check",
            )?;
            if error > maximum {
                maximum = error;
                position = tail[i].index;
            }
            maximum_ratio = maximum_ratio.max(error / bound);
            samples += 1;
        }
        let pass = maximum_ratio <= 1.;
        passed &= pass;
        rows.push(json!({"name":name,"kind":if branch.is_some(){"winding_V"}else{"native_CAP_A"},
            "maximum_error":maximum,"maximum_error_over_native_tolerance_and_roundoff":maximum_ratio,
            "source_index_of_maximum_error":position,"samples":samples,"passed":pass,
            "derivative":"independent variable-step backward quadratic from accepted native history; never curve-fitted to Rust RHS"}));
    }
    need(rows.len() == 14, "all7 native winding and7 CAP histories")?;
    Ok(
        json!({"passed":passed,"rows":rows,"hidden_order_or_Qhistory_exported":false,
        "scope":"Measured Gear2 history consistency; actual hidden integration order is not fabricated"}),
    )
}

fn grid(
    curve: &curve::Curve,
    tail: &VecDeque<Row>,
    map: &Mapping,
    b: &Bound,
    time_grid: (f64, usize),
    continuous_max: &[f64; 35],
    prior_boundary: (&Value, Boundary),
) -> Result<Value> {
    let (previous, boundary) = prior_boundary;
    let (stop, n) = time_grid;
    b.voltage.network.admit_frequencies(&[n as f64 / 2. * F])?;
    let mut x = vec![vec![0.; n]; 35];
    let mut cdx = vec![vec![0.; n]; 35];
    let mut direct = [0_f64; 35];
    let mut powers = BTreeMap::<String, f64>::new();
    let mut core_boundary = 0.;
    let mut native_boundary = 0.;
    let mut heat = 0.;
    let mut sources = Vec::with_capacity(n);
    let mut source_interpolation_max_error_v = 0_f64;
    for k in 0..n {
        let time = stop - PERIOD + PERIOD * k as f64 / n as f64;
        let p = point(curve, b, time, boundary)?;
        source_interpolation_max_error_v =
            source_interpolation_max_error_v.max(p.source_interpolation_error_v);
        for i in 0..35 {
            x[i][k] = p.sample.state[i];
            cdx[i][k] = p.cdx[i];
        }
        update_max(&mut direct, &p.residual)?;
        for (name, value) in p.powers {
            *powers.entry(name).or_default() += value / n as f64;
        }
        core_boundary += p.core_boundary / n as f64;
        heat += p.heat / n as f64;
        let raw = signal::interpolate_raw(tail, time, true)?;
        let total = observe::native_total(&raw, map, &b.voltage)?;
        let physical = map.x(&raw);
        native_boundary += [3, 5, 7, 8]
            .iter()
            .zip(total)
            .map(|(i, a)| physical[*i] * a)
            .sum::<f64>()
            / n as f64;
        sources.push(json!({"indices":p.sample.indices,"fraction":p.sample.fraction}));
    }
    let mut q = vec![vec![0.; n]; 35];
    let reference = x.iter().map(|r| r[0]).collect::<Vec<_>>();
    for k in 0..n {
        let state = x.iter().map(|r| r[k]).collect::<Vec<_>>();
        let mut value = vec![0.; 35];
        b.voltage
            .network
            .charge_increment(&reference, &state, &mut value)?;
        for i in 0..35 {
            q[i][k] = value[i];
        }
    }
    let mut dq = vec![vec![0.; n]; 35];
    let mut spectral_error = [0_f64; 35];
    let mut spectral_residual = [0_f64; 35];
    let mut nyquist = 0_f64;
    for i in 0..35 {
        let (d, _, ny) = signal::spectral_derivative(&q[i])?;
        dq[i] = d;
        nyquist = nyquist.max(ny / b.voltage.equation_scales[i]);
        for k in 0..n {
            spectral_error[i] = spectral_error[i].max((dq[i][k] - cdx[i][k]).abs());
        }
    }
    for k in 0..n {
        let state = x.iter().map(|r| r[k]).collect::<Vec<_>>();
        let mut f = vec![0.; 35];
        b.voltage.network.current(&state, &mut f)?;
        for i in 0..35 {
            let source = if i == b.voltage.rf_source_equation {
                PEAK * (std::f64::consts::TAU * k as f64 / n as f64).cos()
            } else {
                b.voltage.dc_source[i]
            };
            spectral_residual[i] = spectral_residual[i].max((dq[i][k] + f[i] - source).abs());
        }
    }
    let triangle = triangle_bounds(
        continuous_max,
        &direct,
        &spectral_error,
        &b.voltage.equation_scales,
    )?;
    let direct_scaled = (0..35)
        .map(|i| spectral_residual[i] / b.voltage.equation_scales[i])
        .collect::<Vec<_>>();
    let old_powers = previous["native_mean_branch_absorbed_W"]
        .as_object()
        .ok_or(Error::Dimension)?;
    need(
        old_powers.len() == 22 && powers.len() == 22,
        "complete exact power roster",
    )?;
    let mut power_rows = Vec::new();
    let mut powers_pass = true;
    for (name, value) in &powers {
        let native = number(old_powers.get(name).ok_or(Error::Dimension)?)?;
        let pass = power_close(*value, native);
        powers_pass &= pass;
        power_rows.push(json!({"name":name,"C1_W":value,"native_W":native,"passed":pass}));
    }
    let boundary_pass = power_close(core_boundary, native_boundary);
    let balance = powers.values().sum::<f64>() + core_boundary;
    let delivered = -(powers.get("VCC").ok_or(Error::Dimension)?
        + powers.get("VBB").ok_or(Error::Dimension)?);
    let balance_bound =
        0.001 * (delivered.abs() + PEAK * PEAK / (8. * b.voltage.source_ohms)).max(1e-30);
    let thermal_pass = power_close(heat, number(&previous["mean_native_thermal_R_C_law_W"])?)
        && power_close(heat, number(&previous["mean_canonical_core_heat_W"])?);
    let passed = triangle.iter().all(|r| *r <= ROW_GATE)
        && direct_scaled.iter().all(|r| *r <= ROW_GATE)
        && nyquist <= NYQUIST_GATE
        && powers_pass
        && boundary_pass
        && thermal_pass
        && balance.abs() <= balance_bound;
    Ok(
        json!({"samples":n,"passed":passed,"physical35_wave":x,"canonical_qdot35":dq,
        "exact_C1_Cdx35":cdx,"source_interval_coordinates":sources,"equation_scales":b.voltage.equation_scales,
        "source_interpolation_max_error_V":source_interpolation_max_error_v,"source_algebraic_residual_row":b.voltage.rf_source_equation,
        "C1_residual_max35_physical":(0..35).map(|i|continuous_max[i].max(direct[i])).collect::<Vec<_>>(),
        "spectral_reconstruction_difference_max35_physical":spectral_error.as_slice(),
        "triangle_bound35_scaled":triangle,"direct_spectral_residual35_scaled":direct_scaled,
        "original_residual_gate":ROW_GATE,"Nyquist_scaled_envelope":nyquist,"original_Nyquist_gate":NYQUIST_GATE,
        "powers":power_rows,"mean_branch_absorbed_W":powers,"core_boundary_mean_W":core_boundary,
        "native_core_boundary_mean_W":native_boundary,"core_power_passed":boundary_pass,
        "mean_canonical_core_heat_W":heat,"thermal_passed":thermal_pass,
        "full_mean_power_balance_W":balance,"full_mean_power_balance_bound_W":balance_bound,
        "continuous_all_time_nonlinear_enclosure":false,"continuous_tail_proved":false}),
    )
}

fn compare_grids(a: &Value, b: &Value) -> Result<Value> {
    let na = a["samples"].as_u64().ok_or(Error::Dimension)? as usize;
    let nb = b["samples"].as_u64().ok_or(Error::Dimension)? as usize;
    let xa = waves(&a["physical35_wave"], na)?;
    let xb = waves(&b["physical35_wave"], nb)?;
    need(nb.is_multiple_of(na), "nested fixed phase grids")?;
    let mut rows = Vec::new();
    let mut passed = true;
    for i in 0..35 {
        let sampled = (0..na).map(|k| xb[i][k * (nb / na)]).collect::<Vec<_>>();
        let report = compare_wave(
            &xa[i],
            &sampled,
            state_absolute(i),
            if i < 15 || (20..27).contains(&i) {
                1e-13
            } else {
                state_absolute(i)
            },
        )?;
        passed &= report["passed"] == true;
        rows.push(json!({"row":i,"comparison":report}));
    }
    let qa = waves(&a["canonical_qdot35"], na)?;
    let qb = waves(&b["canonical_qdot35"], nb)?;
    let scales = vector(&a["equation_scales"], 35)?;
    need(
        scales == vector(&b["equation_scales"], 35)?,
        "same exact physical equation scales",
    )?;
    let qrows=(0..35).map(|i| {
        let error=(0..na).map(|k|(qa[i][k]-qb[i][k*(nb/na)]).abs()/scales[i]).fold(0.,f64::max);
        passed&=error<=ROW_GATE;json!({"row":i,"maximum_scaled_charge_derivative_difference":error,"bound":ROW_GATE,"passed":error<=ROW_GATE})
    }).collect::<Vec<_>>();
    let pa = a["mean_branch_absorbed_W"]
        .as_object()
        .ok_or(Error::Dimension)?;
    let pb = b["mean_branch_absorbed_W"]
        .as_object()
        .ok_or(Error::Dimension)?;
    need(
        pa.len() == 22 && pa.keys().eq(pb.keys()),
        "same complete22 power identities",
    )?;
    let mut powers = Vec::new();
    for (name, value) in pa {
        let aa = number(value)?;
        let bb = number(&pb[name])?;
        let pass = power_close(aa, bb);
        passed &= pass;
        powers.push(json!({"name":name,"values_W":[aa,bb],"passed":pass}));
    }
    for key in ["core_boundary_mean_W", "mean_canonical_core_heat_W"] {
        let aa = number(&a[key])?;
        let bb = number(&b[key])?;
        let pass = power_close(aa, bb);
        passed &= pass;
        powers.push(json!({"name":key,"values_W":[aa,bb],"passed":pass}));
    }
    Ok(
        json!({"passed":passed,"rows":rows,"charge_derivative_rows":qrows,"powers":powers,"all35":true,"phase_fit":false}),
    )
}

fn compare_wave(a: &[f64], b: &[f64], absolute: f64, harmonic_absolute: f64) -> Result<Value> {
    use num_complex::Complex64 as Z;
    need(
        a.len() == b.len() && a.len() >= 40,
        "complete matched physical waveform",
    )?;
    metaclaw_circuit::finite(a)?;
    metaclaw_circuit::finite(b)?;
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let ar = (a.iter().map(|v| (v - ma).powi(2)).sum::<f64>() / n).sqrt();
    let br = (b.iter().map(|v| (v - mb).powi(2)).sum::<f64>() / n).sqrt();
    let er = (a
        .iter()
        .zip(b)
        .map(|(x, y)| ((x - ma) - (y - mb)).powi(2))
        .sum::<f64>()
        / n)
        .sqrt();
    let ap = a.iter().map(|v| (v - ma).abs()).fold(0., f64::max);
    let bp = b.iter().map(|v| (v - mb).abs()).fold(0., f64::max);
    let ep = a
        .iter()
        .zip(b)
        .map(|(x, y)| ((x - ma) - (y - mb)).abs())
        .fold(0., f64::max);
    let mut passed = mixed(ma, mb, absolute)
        && er <= absolute + 0.001 * ar.max(br)
        && ep <= absolute + 0.001 * ap.max(bp);
    let mut aa = a.iter().map(|v| Z::new(*v, 0.)).collect::<Vec<_>>();
    let mut bb = b.iter().map(|v| Z::new(*v, 0.)).collect::<Vec<_>>();
    let fft = rustfft::FftPlanner::new().plan_fft_forward(a.len());
    fft.process(&mut aa);
    fft.process(&mut bb);
    let harmonics = (1..=19)
        .map(|k| {
            let error = (aa[k] - bb[k]).norm() / n;
            let bound = harmonic_absolute + 0.001 * (aa[k].norm() / n).max(bb[k].norm() / n);
            let pass = error <= bound;
            passed &= pass;
            json!({"h":k,"error":error,"bound":bound,"passed":pass})
        })
        .collect::<Vec<_>>();
    Ok(
        json!({"passed":passed,"DC":[ma,mb],"AC_RMS":[ar,br],"RMS_error":er,
        "AC_peak":[ap,bp],"peak_error":ep,"absolute":absolute,"relative":0.001,"harmonics":harmonics}),
    )
}

fn period(curve: &curve::Curve, stop: f64) -> Result<Value> {
    let mut rows = Vec::new();
    let mut passed = true;
    for i in 0..35 {
        let mut a = Vec::with_capacity(1024);
        let mut b = Vec::with_capacity(1024);
        for k in 0..1024 {
            let phase = PERIOD * k as f64 / 1024.;
            a.push(curve.sample(stop - 2. * PERIOD + phase)?.state[i]);
            b.push(curve.sample(stop - PERIOD + phase)?.state[i]);
        }
        let report = compare_wave(
            &a,
            &b,
            state_absolute(i),
            if i < 15 || (20..27).contains(&i) {
                1e-13
            } else {
                state_absolute(i)
            },
        )?;
        passed &= report["passed"] == true;
        rows.push(json!({"row":i,"comparison":report}));
    }
    Ok(
        json!({"passed":passed,"rows":rows,"window_periods":2,"main1024cycle_settling_qualified":false,
        "phase_fitted":false,"scope":"last2 period diagnostic only; no old settling promotion"}),
    )
}

fn adjacent_scope(adjacent: &mut Value, boundary: Boundary) {
    if boundary.guarded() {
        adjacent["cross_profile_comparisons_passed"] = adjacent["passed"].clone();
        adjacent["same_numerical_profile"] = json!(false);
        adjacent["same_profile_h_convergence"] = json!(false);
        adjacent["passed"] = json!(false);
        adjacent["purpose"] =
            json!("retained older-profile comparison only; no same-profile h convergence claim");
    }
}
pub fn run(c: &Request, output: &Path) -> Result<Value> {
    c.validate()?;
    let boundary = c.boundary()?;
    owner(&c.native_owner, true, boundary)?;
    owner(&c.observer_owner, false, boundary)?;
    let original_controller = read(&c.original_controller_owner)?;
    need(
        original_controller["terminal"]["active_processes"] == 0
            && original_controller["forced"] == false
            && original_controller["timer_joined_before_Job_close"] == true,
        "actual closed original controller, no cleanup invention",
    )?;
    need(
        if c.level == Level::T512 {
            original_controller["accepted"] == false && original_controller["exit"] == 1
        } else {
            original_controller["accepted"] == true && original_controller["exit"] == 0
        },
        "preserve exact original coarse-reader failure versus normal half-step controller",
    )?;
    if boundary.guarded() {
        need(
            original_controller["cap_s"]
                .as_f64()
                .is_some_and(|v| v <= 1800.),
            "guarded original whole owner cap",
        )?;
    }
    let lineage = saved_lineage(c)?;
    let b = bind(&c.native)?;
    let model_proof = model(&c.native, &b)?;
    let previous = prior_result(&c.prior_observation)?;
    prior_flags(&previous, boundary)?;
    if boundary.guarded() {
        need(
            previous["guard_tail_policy"] == c.native.guard_record()?
                && previous["observation"]["guard_tail_policy"] == c.native.guard_record()?,
            "exact prior guarded trace/window policy",
        )?;
    }
    need(
        previous["contract"] == serde_json::to_value(&c.native).map_err(|_| Error::NonFinite)?
            && previous["source_binding"]["spec"] == b.spec
            && previous["source_binding"]["request"] == b.request
            && previous["source_binding"]["binding"] == b.binding
            && previous["model108"] == model_proof,
        "exact original saved observation/source/model identity, no promoted claim",
    )?;
    let old = &previous["observation"];
    original_six(&old["spectral_phase_grids"])?;
    need(
        old["complete_raw_coverage"] == true
            && old["native_source_ratings_passed"] == true
            && old["estimated_derivative_model_domain_passed"] == true
            && old["pilot_only"] == true
            && old["full_reference_qualified"] == false
            && old["statistics"]["rows"] == old["observed_points"]
            && old["statistics"]["model_q_f_evaluations"] == old["observed_points"]
            && old["statistics"]["nonzero_derivative_rows"] == old["observed_points"]
            && old["statistics"]["native_rating_failures"] == 0
            && old["statistics"]["estimated_model_domain_failures"] == 0,
        "retained complete full35/nonzero-derivative diagnostic only",
    )?;
    let stop = c.native.observation_stop()?;
    let (curve, tail, mapping, raw_proof) = read_curve(c, stop)?;
    need(
        raw_proof["raw_points"] == old["observed_points"],
        "same complete raw point count",
    )?;
    let mut log = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output.with_extension("C1-journal.jsonl"))
        .map_err(io)?;
    let start = stop - 2. * PERIOD;
    let mut maximum = [0_f64; 35];
    let mut source_interpolation_max_error_v = 0_f64;
    let mut evaluations = 0usize;
    let mut intervals = 0usize;
    let mut active_position = Value::Null;
    let off_knot_result = (|| -> Result<()> {
        for pair in curve.knots.windows(2) {
            let a = pair[0].time.max(start);
            let z = pair[1].time.min(stop);
            if z <= a {
                continue;
            }
            for fraction in [0., 0.25, 0.5, 0.75, 1.] {
                let time = a + (z - a) * fraction;
                let source_position = curve.sample(time)?;
                active_position = json!({"native_indices":source_position.indices,"native_fraction":source_position.fraction,
                "clipped_window_interval":[a,z],"window_fraction":fraction,"time":time});
                let p = point(&curve, &b, time, boundary)?;
                source_interpolation_max_error_v =
                    source_interpolation_max_error_v.max(p.source_interpolation_error_v);
                update_max(&mut maximum, &p.residual)?;
                evaluations += 1;
            }
            intervals += 1;
            if intervals.is_multiple_of(128) {
                writeln!(log,"{}",json!({"intervals":intervals,"evaluations":evaluations,
                "last_native_indices":[pair[0].index,pair[1].index],"max_residual35_physical":maximum.as_slice(),"source_interpolation_max_error_V":source_interpolation_max_error_v})).map_err(io)?;
                log.flush().map_err(io)?;
            }
        }
        Ok(())
    })();
    writeln!(log,"{}",json!({"terminal":true,"complete":off_knot_result.is_ok(),"intervals":intervals,"evaluations":evaluations,"max_residual35_physical":maximum.as_slice(),"source_interpolation_max_error_V":source_interpolation_max_error_v,"position":active_position,"error":off_knot_result.as_ref().err().map(ToString::to_string)})).map_err(io)?;
    log.flush().map_err(io)?;
    off_knot_result?;
    let history = history(&tail, &mapping, &b, (start, stop))?;
    let mut grids = Vec::new();
    for n in GRIDS {
        let prior = old["spectral_phase_grids"]
            .as_array()
            .ok_or(Error::Dimension)?
            .iter()
            .find(|v| {
                v["samples"] == n && v["interpolation"] == "cubic_hermite_from_local_quadratics"
            })
            .ok_or_else(|| invalid("complete original cubic observation roster"))?;
        grids.push(grid(
            &curve,
            &tail,
            &mapping,
            &b,
            (stop, n),
            &maximum,
            (prior, boundary),
        )?);
    }
    let grid_refinements = vec![
        compare_grids(&grids[0], &grids[1])?,
        compare_grids(&grids[1], &grids[2])?,
    ];
    let mut historical_six = Value::Null;
    let mut adjacent = if let Some(path) = &c.adjacent_c1 {
        let prior = prior_result(path)?;
        adjacent_flags(
            &prior,
            &json!({"spec":b.spec,"request":b.request,"binding":b.binding}),
            boundary,
        )?;
        if boundary.guarded() {
            let flags = prior["old_six_reconstruction_flags"]
                .as_array()
                .ok_or(Error::Dimension)?;
            need(
                flags.len() == 6
                    && flags.iter().enumerate().all(|(i, v)| {
                        v["samples"] == GRIDS[i / 2]
                            && v["interpolation"]
                                == if i.is_multiple_of(2) {
                                    "linear"
                                } else {
                                    "cubic_hermite_from_local_quadratics"
                                }
                            && v["residual_passed"].is_boolean()
                            && v["Nyquist_passed"].is_boolean()
                    }),
                "all historical six flags retained",
            )?;
            need(
                !flags
                    .iter()
                    .all(|v| v["residual_passed"] == true && v["Nyquist_passed"] == true),
                "historical all-six FAILED decision unchanged",
            )?;
            historical_six = prior["old_six_reconstruction_flags"].clone();
        }
        let old_grids = prior["grids"].as_array().ok_or(Error::Dimension)?;
        need(old_grids.len() == 3, "adjacent all3 grids")?;
        let mut comparisons = Vec::new();
        for (a, z) in old_grids.iter().zip(&grids) {
            comparisons.push(compare_grids(a, z)?);
        }
        json!({"available":true,"passed":comparisons.iter().all(|v|v["passed"]==true),"comparisons":comparisons})
    } else {
        json!({"available":false,"passed":false,"coarse_context_only":true})
    };
    adjacent_scope(&mut adjacent, boundary);
    let period = period(&curve, stop)?;
    let passed = grids.iter().all(|v| v["passed"] == true)
        && grid_refinements.iter().all(|v| v["passed"] == true)
        && history["passed"] == true
        && adjacent["passed"] == true
        && period["passed"] == true;
    let mut result = json!({"schema":boundary.result_schema(),"observation_complete":true,
        "request":c,"level":c.level,"source_binding":{"spec":b.spec,"request":b.request,"binding":b.binding},
        "model108":model_proof,"saved_source_lineage":lineage,"raw_proof":raw_proof,"off_knot_intervals":intervals,"off_knot_evaluations":evaluations,
        "original_controller_was_accepted":original_controller["accepted"],"no_original_controller_rewrite":true,
        "knots":"exact accepted native samples","slopes":"independent irregular three-point quadratic; builder has no model/RHS access",
        "grids":grids,"cubic_grid_refinements":grid_refinements,"native_history":history,"adjacent_h":adjacent,"period_diagnostic":period,
        "finite_reference_gates_passed":passed,"old_six_reconstruction_flags":old["spectral_phase_grids"].as_array().unwrap().iter()
            .map(|v|json!({"samples":v["samples"],"interpolation":v["interpolation"],"residual_passed":v["all_rows_scaled_residual_le_1e_6"],"Nyquist_passed":v["Nyquist_envelope_below_one_percent_residual_gate"]})).collect::<Vec<_>>(),
        "original6_decision_unchanged":true,"native_qualified":false,"physical_qualified":false,"silicon_qualified":false,"scientific_qualified":false,"usable_main_reference":false,
        "periodic_settling_qualified":false,"native_PSS_HB_NOISE":false,"native_Qhistory_exported":false,
        "ordinary_solver_success":false,"unrestricted_time_domain_admitted":false,"uniform_nonlinear_all_time_bound_proved":false});
    if boundary != Boundary::NativeExactV1 {
        result["boundary_version"] = json!(boundary.version());
        result["source_boundary"] = json!({"all_actual_native_samples_keep_unchanged_source_gate":true,
            "native_source_gate_V":1e-12 + 1e-9 * PEAK,"source_coordinate_projected":false,
            "off_knot_source_interpolation_max_error_V":source_interpolation_max_error_v,
            "reconstructed_source_governed_by_same_algebraic_row":b.voltage.rf_source_equation,
            "all35_triangle_gate_unchanged":ROW_GATE});
    }
    if boundary.guarded() {
        result["guard_tail_policy"] = c.native.guard_record()?;
        result["guarded_six_reconstruction_diagnostics"] =
            result["old_six_reconstruction_flags"].take();
        result["old_six_reconstruction_flags"] = historical_six;
        result["original_all_six_decision"] = json!("FAILED_UNCHANGED");
        result["local_fixed_window_gates_passed"] = json!(
            grids.iter().all(|v| v["passed"] == true)
                && grid_refinements.iter().all(|v| v["passed"] == true)
                && history["passed"] == true
                && period["passed"] == true
        );
        result["same_profile_h_convergence"] = json!(false);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn polynomial() -> Vec<curve::Knot> {
        [0_f64, 0.125, 0.5, 1.]
            .into_iter()
            .enumerate()
            .map(|(index, time)| curve::Knot {
                index,
                time,
                state: std::array::from_fn(|i| (i + 1) as f64 * (time * time + 2. * time + 3.)),
            })
            .collect()
    }
    #[test]
    fn nonuniform_native_polynomial_has_independent_exact_value_and_derivative() {
        let original = polynomial();
        let curve = curve::Curve::from_native(original.clone()).unwrap();
        for knot in &original {
            assert_eq!(curve.sample(knot.time).unwrap().state, knot.state);
        }
        for t in [0., 0.075, 0.25, 0.6, 1.] {
            let p = curve.sample(t).unwrap();
            for i in 0..35 {
                assert!((p.state[i] - (i + 1) as f64 * (t * t + 2. * t + 3.)).abs() < 1e-12);
                assert!((p.derivative[i] - (i + 1) as f64 * (2. * t + 2.)).abs() < 2e-12);
            }
        }
    }
    #[test]
    fn c1_derivative_is_shared_at_every_native_knot() {
        let curve = curve::Curve::from_native(polynomial()).unwrap();
        for t in [0.125, 0.5] {
            let a = curve.sample(t - 1e-10).unwrap();
            let b = curve.sample(t + 1e-10).unwrap();
            for i in 0..35 {
                assert!((a.derivative[i] - b.derivative[i]).abs() < 2e-8);
            }
        }
    }
    #[test]
    fn malformed_native_knots_and_extrapolation_refuse() {
        assert!(curve::Curve::from_native(polynomial()[..3].to_vec()).is_err());
        for mutate in [0, 1, 2] {
            let mut x = polynomial();
            match mutate {
                0 => x[2].index = 99,
                1 => x[2].time = x[1].time,
                _ => x[2].state[17] = f64::NAN,
            }
            assert!(curve::Curve::from_native(x).is_err());
        }
        let curve = curve::Curve::from_native(polynomial()).unwrap();
        assert!(curve.sample(-1e-9).is_err());
        assert!(curve.sample(1.0001).is_err());
        assert!(curve.sample(f64::INFINITY).is_err());
    }

    struct IndependentLinear {
        calls: AtomicUsize,
    }
    impl DaeModel for IndependentLinear {
        fn dimension(&self) -> usize {
            35
        }
        fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
            out.copy_from_slice(x);
            Ok(())
        }
        fn current(&self, _: &[f64], out: &mut [f64]) -> Result<()> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            out.fill(0.);
            Ok(())
        }
        fn analytic_jacobian(
            &self,
            _: &[f64],
        ) -> Result<Option<metaclaw_circuit::JacobianEntries>> {
            Ok(Some(metaclaw_circuit::JacobianEntries {
                dimension: 35,
                charge: (0..35).map(|i| (i, i, 1.)).collect(),
                current: vec![],
            }))
        }
    }
    #[test]
    fn native_only_slopes_do_not_fit_rhs_and_off_knot_bad_source_is_detected() {
        let model = IndependentLinear {
            calls: AtomicUsize::new(0),
        };
        let knots = (0..4)
            .map(|i| curve::Knot {
                index: i,
                time: i as f64,
                state: [i as f64; 35],
            })
            .collect();
        let curve = curve::Curve::from_native(knots).unwrap();
        assert_eq!(model.calls.load(Ordering::SeqCst), 0);
        let before = curve.sample(0.5).unwrap();
        for t in [0., 1.] {
            let p = curve.sample(t).unwrap();
            let (r, _) = dae_residual(&model, &p.state, &p.derivative, &[1.; 35]).unwrap();
            assert!(r.iter().all(|v| *v == 0.));
        }
        let mut wrong = [1.; 35];
        wrong[17] += 0.25; // t(1-t): zero at both knots, nonzero inside.
        let (r, _) = dae_residual(&model, &before.state, &before.derivative, &wrong).unwrap();
        assert_eq!(r[17], -0.25);
        assert!(r[17].abs() > ROW_GATE);
        let after = curve.sample(0.5).unwrap();
        assert_eq!(before.state, after.state);
        assert_eq!(before.derivative, after.derivative);
    }
    #[test]
    fn triangle_bound_preserves_errors_even_when_direct_errors_cancel() {
        let mut c = [0.; 35];
        let mut e = [0.; 35];
        c[0] = 4e-8;
        e[0] = 4e-8;
        let mut scale = [1.; 35];
        scale[0] = 0.05;
        let bound = triangle_bounds(&c, &[0.; 35], &e, &scale).unwrap();
        assert!((bound[0] - 1.6e-6).abs() < 1e-21);
        assert!(bound[0] > ROW_GATE);
        scale[4] = 0.;
        assert!(triangle_bounds(&c, &[0.; 35], &e, &scale).is_err());
        scale[4] = 1.;
        e[8] = f64::INFINITY;
        assert!(triangle_bounds(&c, &[0.; 35], &e, &scale).is_err());
    }
    fn request() -> Value {
        json!({"schema":"metaclaw.bfq790-native-C1-finite-reference/1","reference_identity":"ng44-XF-history-reference-v1",
            "native":{"schema":"metaclaw.bfq790-native-rf-observation/1","case_id":"format_cost_pilot",
                "rf_spec":"C:/unit/spec","public_request":"C:/unit/request","binding":"C:/unit/binding",
                "native_raw":"C:/unit/raw","model_file":"C:/unit/model","native_model108":"C:/unit/108",
                "maximum_raw_bytes":2147483648_u64,"maximum_tail_bytes":1048576},
            "level":"T512","window_periods":2,"phase_grids":[1024,2048,4096],"prior_observation":"C:/unit/prior",
            "saved_source_fence":"C:/unit/fence","native_deck":"C:/unit/deck","native_owner":"C:/unit/native-owner",
            "observer_owner":"C:/unit/observer-owner","original_controller_owner":"C:/unit/original-owner","adjacent_c1":null})
    }
    #[test]
    fn closed_c1_schema_level_and_all_grid_controls() {
        let v = request();
        serde_json::from_value::<Request>(v.clone())
            .unwrap()
            .validate()
            .unwrap();
        for (field, value) in [
            ("window_periods", json!(3)),
            ("phase_grids", json!([1024, 2048])),
            ("schema", json!("other")),
            ("reference_identity", json!("official44")),
            ("level", json!("T1024")),
        ] {
            let mut bad = v.clone();
            bad[field] = value;
            assert!(
                serde_json::from_value::<Request>(bad)
                    .unwrap()
                    .validate()
                    .is_err()
            );
        }
        let mut bad = v;
        bad["hidden_tolerance_override"] = json!(1e-3);
        assert!(serde_json::from_value::<Request>(bad).is_err());
    }
    #[test]
    fn promoted_or_missing_prior_claims_refuse() {
        let base = json!({"schema":"metaclaw.bfq790-native-rf-observation-result/2","observation_complete":true,
            "native_qualified":false,"physical_qualified":false,"silicon_qualified":false,"native_Qhistory_exported":false,
            "observation":{"ordinary_solver_success":false,"full_reference_qualified":false}});
        prior_flags(&base, Boundary::NativeExactV1).unwrap();
        for key in [
            "native_qualified",
            "physical_qualified",
            "silicon_qualified",
            "native_Qhistory_exported",
            "scientific_qualified",
        ] {
            let mut bad = base.clone();
            bad[key] = json!(true);
            assert!(prior_flags(&bad, Boundary::NativeExactV1).is_err());
        }
        let mut bad = base.clone();
        bad.as_object_mut().unwrap().remove("native_qualified");
        assert!(prior_flags(&bad, Boundary::NativeExactV1).is_err());
        let mut bad = base;
        bad["observation"]["ordinary_solver_success"] = json!(1);
        assert!(prior_flags(&bad, Boundary::NativeExactV1).is_err());
    }
    #[test]
    fn adjacent_source_and_promoted_claims_refuse_before_comparison() {
        let source = json!({"fixed_physical_source":1});
        let base = json!({"schema":"metaclaw.bfq790-native-C1-finite-result/1","observation_complete":true,
            "physical_qualified":false,"native_qualified":false,"scientific_qualified":false,"ordinary_solver_success":false,
            "usable_main_reference":false,"original6_decision_unchanged":true,"source_binding":source,
            "level":"T512","request":request(),"grids":[{"samples":1024},{"samples":2048},{"samples":4096}]});
        adjacent_flags(&base, &source, Boundary::NativeExactV1).unwrap();
        assert!(
            adjacent_flags(
                &base,
                &json!({"different_source":1}),
                Boundary::NativeExactV1
            )
            .is_err()
        );
        for key in [
            "physical_qualified",
            "native_qualified",
            "scientific_qualified",
            "ordinary_solver_success",
            "usable_main_reference",
        ] {
            let mut bad = base.clone();
            bad[key] = json!(true);
            assert!(adjacent_flags(&bad, &source, Boundary::NativeExactV1).is_err());
        }
        let mut bad = base;
        bad["grids"][2]["samples"] = json!(2048);
        assert!(adjacent_flags(&bad, &source, Boundary::NativeExactV1).is_err());
    }
    #[test]
    fn missing_linear_or_relabelled_original_grid_never_disappears() {
        let rows = GRIDS
            .into_iter()
            .flat_map(|n| {
                ["linear","cubic_hermite_from_local_quadratics"].map(|kind|
            json!({"samples":n,"interpolation":kind,"all_rows_scaled_residual_le_1e_6":false,
                "Nyquist_envelope_below_one_percent_residual_gate":false}))
            })
            .collect::<Vec<_>>();
        original_six(&json!(rows)).unwrap();
        let mut missing = rows.clone();
        missing.remove(0);
        assert!(original_six(&json!(missing)).is_err());
        let mut bad = rows.clone();
        bad[0]["interpolation"] = json!("cubic_hermite_from_local_quadratics");
        assert!(original_six(&json!(bad)).is_err());
        let mut bad = rows;
        bad[4]["samples"] = json!(2048);
        assert!(original_six(&json!(bad)).is_err());
    }
    #[test]
    fn original_phase_and_weak_quantity_comparisons_are_not_dropped() {
        let a = (0..1024)
            .map(|k| 1e-3 * (std::f64::consts::TAU * k as f64 / 1024.).cos())
            .collect::<Vec<_>>();
        let b = a.iter().map(|v| -v).collect::<Vec<_>>();
        assert!(compare_wave(&a, &a, 1e-10, 1e-13).unwrap()["passed"] == true);
        assert!(compare_wave(&a, &b, 1e-10, 1e-13).unwrap()["passed"] == false);
        let weak = a.iter().map(|v| v * 1e-9).collect::<Vec<_>>();
        let zero = vec![0.; 1024];
        assert!(compare_wave(&weak, &zero, 0., 0.).unwrap()["passed"] == false);
    }
    struct SourceConstraint;
    impl DaeModel for SourceConstraint {
        fn dimension(&self) -> usize {
            35
        }
        fn charge(&self, _: &[f64], out: &mut [f64]) -> Result<()> {
            out.fill(0.);
            Ok(())
        }
        fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
            out.fill(0.);
            out[34] = x[14];
            Ok(())
        }
        fn analytic_jacobian(
            &self,
            _: &[f64],
        ) -> Result<Option<metaclaw_circuit::JacobianEntries>> {
            Ok(Some(metaclaw_circuit::JacobianEntries {
                dimension: 35,
                charge: vec![],
                current: vec![(34, 14, 1.)],
            }))
        }
    }
    #[test]
    fn exact_saved_native_phase_and_off_knot_boundary_counterexample() {
        // Literal binary64 native records78034..78037, not a model-generated fixture.
        let native = [
            (6.300367797147023e-5, 0.0009989321035751367),
            (6.300465453397023e-5, 0.0009982899125419843),
            (6.300563109647023e-5, 0.0009974973827200026),
            (6.300660765897023e-5, 0.0009965546334612674),
        ];
        let knots = native
            .iter()
            .enumerate()
            .map(|(i, (time, value))| {
                source_readback(*value, *time, 25.).unwrap();
                let mut state = [0.; 35];
                state[14] = *value;
                curve::Knot {
                    index: 78034 + i,
                    time: *time,
                    state,
                }
            })
            .collect();
        let curve = curve::Curve::from_native(knots).unwrap();
        let at = 6.300538695584523e-5;
        let sample = curve.sample(at).unwrap();
        assert!(source_readback(sample.state[14], at, 25.).is_err());
        assert!(reconstructed_source(sample.state[14], at, Boundary::NativeExactV1).is_err());
        let (known, error) =
            reconstructed_source(sample.state[14], at, Boundary::ReconstructionResidualV2).unwrap();
        // Independent80-digit generic Hermite evaluation retained in diagnosis.
        let extended_precision_expected = 2.2516465688487974e-12;
        assert!((error - extended_precision_expected).abs() < 2e-18);
        assert!(error > 1e-12 + 1e-9 * PEAK);
        let mut source = [0.; 35];
        source[34] = known;
        let (residual, _) = dae_residual(
            &SourceConstraint,
            &sample.state,
            &sample.derivative,
            &source,
        )
        .unwrap();
        assert_eq!(residual[34].abs(), error);
        let absolute = std::array::from_fn(|i| residual[i].abs());
        let triangle = triangle_bounds(&absolute, &[0.; 35], &[0.; 35], &[1.; 35]).unwrap();
        assert_eq!(triangle[34], error);
        assert_eq!(curve.sample(at).unwrap().state[14], sample.state[14]); // No projection.
        source[34] += 2e-6;
        let (changed, _) = dae_residual(
            &SourceConstraint,
            &sample.state,
            &sample.derivative,
            &source,
        )
        .unwrap();
        assert!(changed[34].abs() > ROW_GATE); // Row34 is never omitted or relaxed.
        for (time, value) in native {
            assert!(source_readback(value + 1e-10, time, 25.).is_err());
            assert!(source_readback(-value, time, 25.).is_err());
        }
    }
    #[test]
    fn boundary_versions_are_closed_and_legacy_wire_and_behavior_remain_strict() {
        let old = request();
        let v1: Request = serde_json::from_value(old.clone()).unwrap();
        assert_eq!(v1.boundary().unwrap(), Boundary::NativeExactV1);
        assert_eq!(serde_json::to_value(&v1).unwrap(), old);
        let mut v2 = old.clone();
        v2["schema"] = json!("metaclaw.bfq790-native-C1-finite-reference/2");
        v2["boundary_version"] = json!(2);
        let new: Request = serde_json::from_value(v2.clone()).unwrap();
        new.validate().unwrap();
        assert_eq!(new.boundary().unwrap(), Boundary::ReconstructionResidualV2);
        for (schema, version) in [
            ("metaclaw.bfq790-native-C1-finite-reference/1", 2),
            ("metaclaw.bfq790-native-C1-finite-reference/2", 1),
        ] {
            let mut bad = v2.clone();
            bad["schema"] = json!(schema);
            bad["boundary_version"] = json!(version);
            assert!(
                serde_json::from_value::<Request>(bad)
                    .unwrap()
                    .validate()
                    .is_err()
            );
        }
        let mut absent = v2.clone();
        absent.as_object_mut().unwrap().remove("boundary_version");
        assert!(
            serde_json::from_value::<Request>(absent)
                .unwrap()
                .validate()
                .is_err()
        );
        let source = json!({"fixed_source":1});
        let prior = json!({"schema":"metaclaw.bfq790-native-C1-finite-result/2","boundary_version":2,"observation_complete":true,
            "physical_qualified":false,"native_qualified":false,"scientific_qualified":false,"ordinary_solver_success":false,
            "usable_main_reference":false,"original6_decision_unchanged":true,"source_binding":source,"level":"T512","request":v2,
            "grids":[{"samples":1024},{"samples":2048},{"samples":4096}]});
        adjacent_flags(&prior, &source, Boundary::ReconstructionResidualV2).unwrap();
        assert!(adjacent_flags(&prior, &source, Boundary::NativeExactV1).is_err());
        let mut mixed = prior.clone();
        mixed["request"] = old;
        assert!(adjacent_flags(&mixed, &source, Boundary::ReconstructionResidualV2).is_err());
    }
    #[test]
    fn passing_cross_profile_comparison_never_becomes_same_profile_h_proof() {
        let old = json!({"available":true,"passed":true});
        let mut legacy = old.clone();
        adjacent_scope(&mut legacy, Boundary::ReconstructionResidualV2);
        assert_eq!(legacy, old);
        let mut new = old;
        adjacent_scope(&mut new, Boundary::GuardTailResidualV3);
        assert_eq!(new["cross_profile_comparisons_passed"], true);
        assert_eq!(new["same_profile_h_convergence"], false);
        assert_eq!(new["passed"], false);
    }
    #[test]
    fn guarded_request_cannot_relabel_a_legacy_last_period_or_claim_same_profile_h() {
        let mut v = request();
        v["schema"] = json!("metaclaw.bfq790-native-C1-finite-reference/3");
        v["boundary_version"] = json!(3);
        v["fixed_observation_window_cycles"] = json!([126, 128]);
        v["native_TSTOP_cycles"] = json!(128.25);
        v["level"] = json!("T4096");
        v["adjacent_c1"] = json!("C:/unit/half-v2");
        v["native"]["schema"] = json!("metaclaw.bfq790-native-rf-observation/2");
        v["native"]["case_id"] = json!("tight_guard_tail_01");
        v["native"]["guard_tail_profile"] = json!("tight_guard_tail_01");
        let c: Request = serde_json::from_value(v.clone()).unwrap();
        c.validate().unwrap();
        assert_eq!(c.native.observation_stop().unwrap(), 128. * PERIOD);
        assert_eq!(c.native.controls().unwrap().0, 128.25 * PERIOD);
        for (key, wrong) in [
            ("fixed_observation_window_cycles", json!([127, 129])),
            ("native_TSTOP_cycles", json!(128.)),
            ("boundary_version", json!(2)),
            ("level", json!("T1024")),
            ("adjacent_c1", Value::Null),
        ] {
            let mut bad = v.clone();
            bad[key] = wrong;
            assert!(
                serde_json::from_value::<Request>(bad)
                    .unwrap()
                    .validate()
                    .is_err()
            );
        }
        let mut legacy = request();
        legacy["boundary_version"] = json!(2);
        legacy["schema"] = json!("metaclaw.bfq790-native-C1-finite-reference/2");
        legacy["fixed_observation_window_cycles"] = json!([126, 128]);
        assert!(
            serde_json::from_value::<Request>(legacy)
                .unwrap()
                .validate()
                .is_err()
        );
    }
    #[test]
    fn balanced4_schema_native_profile_and_prior_are_bound_without_changing3() {
        let mut v = request();
        v["schema"] = json!("metaclaw.bfq790-native-C1-finite-reference/4");
        v["boundary_version"] = json!(4);
        v["fixed_observation_window_cycles"] = json!([126, 128]);
        v["native_TSTOP_cycles"] = json!(128.25);
        v["level"] = json!("T4096");
        v["adjacent_c1"] = json!("C:/unit/half-v2");
        v["native"]["schema"] = json!("metaclaw.bfq790-native-rf-observation/4");
        v["native"]["case_id"] = json!("balanced_guard_tail_01");
        v["native"]["guard_tail_profile"] = json!("balanced_guard_tail_01");
        let c: Request = serde_json::from_value(v.clone()).unwrap();
        c.validate().unwrap();
        assert_eq!(c.boundary().unwrap(), Boundary::GuardTailBalancedV4);
        assert_eq!(
            c.boundary().unwrap().result_schema(),
            "metaclaw.bfq790-native-C1-finite-result/4"
        );
        for (key, value) in [
            ("boundary_version", json!(3)),
            ("native_TSTOP_cycles", json!(128.)),
            ("fixed_observation_window_cycles", json!([127, 129])),
            ("level", json!("T1024")),
        ] {
            let mut bad = v.clone();
            bad[key] = value;
            assert!(
                serde_json::from_value::<Request>(bad)
                    .unwrap()
                    .validate()
                    .is_err()
            );
        }
        let mut mixed = v.clone();
        mixed["schema"] = json!("metaclaw.bfq790-native-C1-finite-reference/3");
        mixed["boundary_version"] = json!(3);
        assert!(
            serde_json::from_value::<Request>(mixed)
                .unwrap()
                .validate()
                .is_err()
        );
        let mut mixed = v;
        mixed["native"]["schema"] = json!("metaclaw.bfq790-native-rf-observation/2");
        mixed["native"]["case_id"] = json!("tight_guard_tail_01");
        mixed["native"]["guard_tail_profile"] = json!("tight_guard_tail_01");
        assert!(
            serde_json::from_value::<Request>(mixed)
                .unwrap()
                .validate()
                .is_err()
        );
        let prior = json!({"schema":"metaclaw.bfq790-native-rf-observation-result/4","observation_complete":true,
            "native_qualified":false,"physical_qualified":false,"silicon_qualified":false,"native_Qhistory_exported":false,
            "observation":{"ordinary_solver_success":false,"full_reference_qualified":false}});
        prior_flags(&prior, Boundary::GuardTailBalancedV4).unwrap();
        assert!(prior_flags(&prior, Boundary::GuardTailResidualV3).is_err());
        let mut old = prior;
        old["schema"] = json!("metaclaw.bfq790-native-rf-observation-result/3");
        prior_flags(&old, Boundary::GuardTailResidualV3).unwrap();
        assert!(prior_flags(&old, Boundary::GuardTailBalancedV4).is_err());
    }
    #[test]
    fn balanced4_keeps_source_row_triangle_and_cross_profile_refinement_false() {
        let t = 126. * PERIOD + 0.123 * PERIOD;
        let value = PEAK * (std::f64::consts::TAU * F * t).cos() + 2.2516465688e-12;
        assert_eq!(
            reconstructed_source(value, t, Boundary::GuardTailResidualV3).unwrap(),
            reconstructed_source(value, t, Boundary::GuardTailBalancedV4).unwrap()
        );
        assert!(source_readback(value, t, 25.).is_err());
        assert_eq!(ROW_GATE, 1e-6);
        assert_eq!(NYQUIST_GATE, 1e-8);
        assert_eq!(GRIDS, [1024, 2048, 4096]);
        let mut v = json!({"passed":true});
        adjacent_scope(&mut v, Boundary::GuardTailBalancedV4);
        assert_eq!(v["passed"], false);
        assert_eq!(v["cross_profile_comparisons_passed"], true);
        assert_eq!(v["same_profile_h_convergence"], false);
    }
    #[test]
    fn exact_sinusoid_demonstrates_linear_fft_kink_and_c1_error() {
        let raw_n = 1024;
        let h = PERIOD / raw_n as f64;
        let origin = 4. * PERIOD;
        let offset = 0.493210858;
        let amplitude = 56e-6;
        let omega = std::f64::consts::TAU * F;
        let knots = (0..raw_n + 5)
            .map(|i| {
                let time = origin + (i as f64 - 2. + offset) * h;
                let mut state = [0.; 35];
                state[0] = amplitude * (omega * time).sin();
                curve::Knot {
                    index: i,
                    time,
                    state,
                }
            })
            .collect();
        let curve = curve::Curve::from_native(knots).unwrap();
        let mut linear = Vec::new();
        let mut cubic = Vec::new();
        let mut expected = Vec::new();
        for k in 0..4096 {
            let t = origin + PERIOD * k as f64 / 4096.;
            let z = (t - origin) / h - offset;
            let j = z.floor();
            let u = z - j;
            let a = amplitude * (omega * (origin + (j + offset) * h)).sin();
            let b = amplitude * (omega * (origin + (j + offset + 1.) * h)).sin();
            linear.push((1. - u) * a + u * b);
            cubic.push(curve.sample(t).unwrap().state[0]);
            expected.push(amplitude * omega * (omega * t).cos());
        }
        let ld = signal::spectral_derivative(&linear).unwrap().0;
        let cd = signal::spectral_derivative(&cubic).unwrap().0;
        let error = |d: &[f64]| {
            d.iter()
                .zip(&expected)
                .map(|(a, b)| 47e-6 * (a - b).abs())
                .fold(0., f64::max)
        };
        assert!(error(&ld) > 10e-6);
        assert!(error(&cd) < ROW_GATE);
    }
}
