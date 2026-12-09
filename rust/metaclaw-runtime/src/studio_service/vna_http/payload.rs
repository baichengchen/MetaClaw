use super::{Reply, response};
use metaclaw_harp::{
    network::{Network, NetworkError, Result, io},
    vna::{
        self, Conditioning, Fixtures,
        calibration::{PortExtension, SolTerms, solve_ideal_sol},
        sweep::{FixtureSide, MAX_S_ENTRIES, Stimulus},
        tdr::{DisplayGate, TdrSettings, TdrWaveform},
        touchstone::{self, Format, FrequencyUnit},
        traces::{self, Comparison, LimitMask, MaskMetric, TraceAnalysis},
    },
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    schema: Option<RequestSchema>,
    touchstone: Option<String>,
    network: Option<Value>,
    ports: Option<usize>,
    #[serde(default)]
    settings: Settings,
    // Export encoding; analysis returns the numerical arrays directly.
    format: Option<String>,
    unit: Option<String>,
}

#[derive(Deserialize)]
enum RequestSchema {
    #[serde(rename = "metaclaw.vna-analyze-request/1")]
    Instrument,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Settings {
    z0: Option<f64>,
    stimulus: Option<Stimulus>,
    port_extensions: Vec<PortExtension>,
    deembed: Option<FixtureFiles>,
    fixture: Option<SingleFixture>,
    solt: Option<Calibration>,
    tdr: Option<TdrSettings>,
    gate: Option<DisplayGate>,
    limit_mask: Vec<Mask>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SingleFixture {
    touchstone: String,
    side: FixtureSide,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum LimitDirection {
    Min,
    Max,
}

/// The desktop instrument also draws direct upper/lower lines on log |S|.
#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Mask {
    Physical(LimitMask),
    Display {
        parameter: String,
        kind: LimitDirection,
        level_db: f64,
        start_hz: f64,
        stop_hz: f64,
    },
}

impl From<Mask> for LimitMask {
    fn from(mask: Mask) -> Self {
        match mask {
            Mask::Physical(rule) => rule,
            Mask::Display {
                parameter,
                kind,
                level_db,
                start_hz,
                stop_hz,
            } => Self {
                parameter,
                metric: MaskMetric::LogMagDb,
                op: match kind {
                    LimitDirection::Min => Comparison::Ge,
                    LimitDirection::Max => Comparison::Le,
                },
                limit_db: level_db,
                f_min_hz: start_hz,
                f_max_hz: stop_hz,
            },
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FixtureFiles {
    left: Source,
    right: Source,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Source {
    ports: Option<usize>,
    touchstone: Option<String>,
    network: Option<Value>,
}

impl Source {
    fn decode(self) -> Result<Network> {
        if self.ports.is_some_and(|n| !(1..=4).contains(&n)) {
            return Err("VNA port count must be between 1 and 4".into());
        }
        let net = match (self.touchstone, self.network) {
            (Some(text), None) => touchstone::read(&text, self.ports)?,
            (None, Some(mut value)) => {
                if value.get("schema").is_none() {
                    complete_compact_network(&mut value)?;
                }
                io::from_json(&value)?
            }
            _ => return Err("Supply exactly one of touchstone and network".into()),
        };
        if !(1..=4).contains(&net.ports) || self.ports.is_some_and(|n| n != net.ports) {
            return Err("Network dimensions differ from the VNA port count".into());
        }
        // Each S value generates multiple result arrays. Bound this expansion
        // before transforms, marker searches and JSON serialization.
        if net.s.len() * net.ports * net.ports > MAX_S_ENTRIES {
            return Err("VNA request exceeds 131072 complex S entries per network".into());
        }
        Ok(net)
    }
}

/// Adapt the short instrument input to the existing network reader, which
/// validates frequencies, matrix shapes, wave conventions and complex samples.
fn complete_compact_network(value: &mut Value) -> Result<()> {
    let obj = value.as_object_mut().ok_or("network must be an object")?;
    if obj
        .keys()
        .any(|k| !["ports", "s", "frequencies_hz", "z0", "reference_ohms"].contains(&k.as_str()))
    {
        return Err("Unknown compact network field".into());
    }
    let n = obj
        .get("s")
        .and_then(|s| s.get(0))
        .and_then(Value::as_array)
        .map(Vec::len)
        .filter(|n| (1..=4).contains(n))
        .ok_or("Expected a frequency-major S matrix for 1 to 4 ports")?;
    let z0 = obj.remove("z0");
    if z0.is_some() && obj.contains_key("reference_ohms") {
        return Err("Supply either source z0 or reference_ohms".into());
    }
    if !obj.contains_key("reference_ohms") {
        let z0 = match z0 {
            Some(v) => io::number(&v, "source z0")?,
            None => 50.0,
        };
        obj.insert("reference_ohms".into(), json!(vec![z0; n]));
    }
    obj.insert("schema".into(), json!("metahz.network-postprocess/1"));
    obj.insert("wave_convention".into(), json!("power"));
    Ok(())
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Calibration {
    Constant(SolInput),
    PerFrequency(Vec<SolInput>),
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum SolInput {
    Terms {
        e00: Value,
        e11: Value,
        e10e01: Value,
    },
    Standards {
        open: Value,
        short: Value,
        load: Value,
    },
}

impl SolInput {
    fn terms(self) -> Result<SolTerms> {
        match self {
            Self::Terms { e00, e11, e10e01 } => Ok(SolTerms {
                e00: io::complex(&e00)?,
                e11: io::complex(&e11)?,
                e10e01: io::complex(&e10e01)?,
            }),
            Self::Standards { open, short, load } => solve_ideal_sol(
                io::complex(&open)?,
                io::complex(&short)?,
                io::complex(&load)?,
            ),
        }
    }
}

#[derive(Serialize)]
struct Analysis<'a> {
    schema: &'static str,
    ports: usize,
    frequencies_hz: &'a [f64],
    reference_ohms: Vec<f64>,
    #[serde(flatten)]
    traces: TraceAnalysis,
    tdr: Option<TdrWaveform>,
    #[serde(skip_serializing_if = "Option::is_none")]
    touchstone: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    limit_mask: Option<DisplayVerdict>,
}

#[derive(Serialize)]
struct DisplayVerdict {
    pass: Option<bool>,
}

impl Request {
    pub(super) fn execute(self, export: bool) -> Result<Reply> {
        let Self {
            schema,
            touchstone,
            network,
            ports,
            settings,
            format,
            unit,
        } = self;
        if !export && (format.is_some() || unit.is_some()) {
            return Err("format and unit apply only to Touchstone export".into());
        }
        let format = match format
            .as_deref()
            .unwrap_or("RI")
            .to_ascii_uppercase()
            .as_str()
        {
            "RI" => Format::Ri,
            "MA" => Format::Ma,
            "DB" => Format::Db,
            _ => return Err("Touchstone format must be RI, MA or DB".into()),
        };
        let unit = FrequencyUnit::parse(unit.as_deref().unwrap_or("Hz"))?;
        if settings.limit_mask.len() > 64 {
            return Err("At most 64 limit masks may be evaluated in one request".into());
        }
        let masks: Vec<_> = settings
            .limit_mask
            .into_iter()
            .map(LimitMask::from)
            .collect();
        let measured = Source {
            touchstone,
            network,
            ports,
        }
        .decode()?;
        let conditioning = Conditioning {
            z0: settings.z0,
            stimulus: settings.stimulus,
            port_extensions: settings.port_extensions,
            tdr: settings.tdr,
            gate: settings.gate,
            deembed: match (settings.deembed, settings.fixture) {
                (Some(pair), None) => Some(Fixtures::Cascade {
                    left: pair.left.decode()?,
                    right: pair.right.decode()?,
                }),
                (None, Some(single)) => Some(Fixtures::Single {
                    fixture: Source {
                        touchstone: Some(single.touchstone),
                        ports: Some(2),
                        network: None,
                    }
                    .decode()?,
                    side: single.side,
                }),
                (None, None) => None,
                _ => return Err("Choose either fixture or deembed".into()),
            },
            solt: settings
                .solt
                .map(|calibration| match calibration {
                    Calibration::Constant(c) => Ok(vec![c.terms()?]),
                    Calibration::PerFrequency(c) => {
                        c.into_iter().map(SolInput::terms).collect::<Result<_>>()
                    }
                })
                .transpose()?,
        };
        let (net, tdr) = vna::condition(measured, &conditioning)?;
        if export {
            // A caller can re-use its analyze request unchanged. Validate its
            // mask settings even though the attachment only encodes S.
            if !masks.is_empty() {
                traces::analyze(&net, &masks)?;
            }
            let bytes = touchstone::write_with_unit(&net, format, unit)?.into_bytes();
            let mut reply = response(200, "text/plain; charset=us-ascii", bytes);
            reply.headers.insert(
                "Content-Disposition".into(),
                format!("attachment; filename=\"vna.s{}p\"", net.ports),
            );
            return Ok(reply);
        }
        let traces = traces::analyze(&net, &masks)?;
        let limit_mask = schema.as_ref().map(|_| DisplayVerdict {
            pass: traces.mask_verdict.passed,
        });
        let analysis = Analysis {
            schema: "metahz.vna-analysis/1",
            ports: net.ports,
            frequencies_hz: &net.frequencies_hz,
            reference_ohms: net.reference_impedances.iter().map(|z| z.re).collect(),
            traces,
            tdr,
            touchstone: schema
                .map(|_| touchstone::write(&net, Format::Ri))
                .transpose()?,
            limit_mask,
        };
        let body = serde_json::to_vec(&analysis).map_err(|e| NetworkError(e.to_string()))?;
        Ok(response(200, "application/json", body))
    }
}
