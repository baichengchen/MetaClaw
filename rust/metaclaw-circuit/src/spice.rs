//! Explicit elementary SPICE import into the canonical charge/current MNA.
//!
//! Admitted records are R/C/L and independent V/I sources with numeric DC,
//! peak AC magnitude/phase, and three-argument SIN(offset, peak, Hz). The
//! default parser consumes the first physical line as the standard SPICE title;
//! `parse_without_title` makes title-free input explicit. Node names are ASCII
//! case-insensitive, retained in first-seen order with their original aliases.
//! Only node `0` is ground. No file is opened and no simulator is launched.
//!
//! Models, subcircuits, behavioral sources, analyses, arbitrary expressions,
//! includes/libraries and unimplemented devices refuse with line diagnostics.
//! Nothing here maps a foundry device onto an elementary surrogate.
use crate::{
    DaeModel, Error, TimeSource,
    hb::{Fourier, Lattice, Spectrum},
    network::{Element, Network},
};
use num_complex::Complex64;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiagnosticCode {
    Syntax,
    Unsupported,
    Duplicate,
    Value,
    Budget,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpiceError {
    pub line: usize,
    pub end_line: usize,
    pub code: DiagnosticCode,
    pub message: String,
    pub record: String,
}
impl std::fmt::Display for SpiceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SPICE line {}: {}", self.line, self.message)
    }
}
impl std::error::Error for SpiceError {}
type Result<T> = std::result::Result<T, SpiceError>;
#[derive(Clone, Debug)]
struct LogicalLine {
    first: usize,
    last: usize,
    text: String,
}
fn diagnostic(line: &LogicalLine, code: DiagnosticCode, message: impl Into<String>) -> SpiceError {
    SpiceError {
        line: line.first,
        end_line: line.last,
        code,
        message: message.into(),
        record: line.text.clone(),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct NodeName {
    pub name: String,
    pub aliases: Vec<String>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcSource {
    pub peak_magnitude: f64,
    pub phase_degrees: f64,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SinSource {
    pub offset: f64,
    pub peak_amplitude: f64,
    pub frequency_hz: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SourceDefinition {
    /// Operating-point value. When omitted, the admitted SIN starts at its offset.
    pub dc: f64,
    pub ac: Option<AcSource>,
    pub sine: Option<SinSource>,
}
#[derive(Clone, Debug, PartialEq)]
pub enum DeviceKind {
    Resistor { ohms: f64 },
    Capacitor { farads: f64 },
    Inductor { henries: f64 },
    Voltage { source: SourceDefinition },
    Current { source: SourceDefinition },
}
#[derive(Clone, Debug, PartialEq)]
pub struct Device {
    pub name: String,
    pub positive: Option<usize>,
    pub negative: Option<usize>,
    pub original_nodes: [String; 2],
    pub kind: DeviceKind,
    pub line: usize,
    pub end_line: usize,
}
#[derive(Clone, Debug)]
pub struct NetlistIr {
    title: String,
    nodes: Vec<NodeName>,
    devices: Vec<Device>,
}
impl NetlistIr {
    pub fn title(&self) -> &str {
        &self.title
    }
    pub fn nodes(&self) -> &[NodeName] {
        &self.nodes
    }
    pub fn devices(&self) -> &[Device] {
        &self.devices
    }
    /// Deterministic semantic serialization, preserving device/node spelling
    /// and ordering. Original formatting/comments are not executable state.
    pub fn serialize(&self) -> String {
        let title = if self.title.is_empty() {
            "Imported elementary circuit"
        } else {
            &self.title
        };
        let mut text = format!("{title}\n");
        for device in &self.devices {
            text += &format!(
                "{} {} {}",
                device.name, device.original_nodes[0], device.original_nodes[1]
            );
            match &device.kind {
                DeviceKind::Resistor { ohms } => text += &format!(" {ohms:.17e}"),
                DeviceKind::Capacitor { farads } => text += &format!(" {farads:.17e}"),
                DeviceKind::Inductor { henries } => text += &format!(" {henries:.17e}"),
                DeviceKind::Voltage { source } | DeviceKind::Current { source } => {
                    text += &format!(" DC {:.17e}", source.dc);
                    if let Some(ac) = source.ac {
                        text +=
                            &format!(" AC {:.17e} {:.17e}", ac.peak_magnitude, ac.phase_degrees);
                    }
                    if let Some(s) = source.sine {
                        text += &format!(
                            " SIN({:.17e} {:.17e} {:.17e})",
                            s.offset, s.peak_amplitude, s.frequency_hz
                        );
                    }
                }
            }
            text.push('\n');
        }
        text += ".end\n";
        text
    }
    pub fn lower(&self) -> Result<ImportedCircuit> {
        let mut elements = Vec::new();
        let mut sources = Vec::new();
        for device in &self.devices {
            let positive = device.positive;
            let negative = device.negative;
            match &device.kind {
                DeviceKind::Resistor { ohms } => elements.push(Element::Resistor {
                    positive,
                    negative,
                    ohms: *ohms,
                }),
                DeviceKind::Capacitor { farads } => elements.push(Element::Capacitor {
                    positive,
                    negative,
                    farads: *farads,
                }),
                DeviceKind::Inductor { henries } => elements.push(Element::Inductor {
                    positive,
                    negative,
                    henries: *henries,
                    series_ohms: 0.,
                }),
                DeviceKind::Voltage { source } => {
                    let target = SourceTarget::VoltageBranch {
                        element_index: elements.len(),
                    };
                    elements.push(Element::VoltageSource { positive, negative });
                    sources.push(IndependentSource {
                        name: device.name.clone(),
                        line: device.line,
                        target,
                        definition: source.clone(),
                    });
                }
                DeviceKind::Current { source } => sources.push(IndependentSource {
                    name: device.name.clone(),
                    line: device.line,
                    target: SourceTarget::CurrentInjection { positive, negative },
                    definition: source.clone(),
                }),
            }
        }
        let network = Network {
            node_count: self.nodes.len(),
            elements,
        };
        network.validate().map_err(|e| SpiceError {
            line: 0,
            end_line: 0,
            code: DiagnosticCode::Value,
            message: format!("canonical network admission: {e}"),
            record: String::new(),
        })?;
        Ok(ImportedCircuit {
            network,
            nodes: self.nodes.clone(),
            sources,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum SourceTarget {
    VoltageBranch {
        element_index: usize,
    },
    /// SPICE positive current flows p -> n. RHS is -I at p and +I at n.
    CurrentInjection {
        positive: Option<usize>,
        negative: Option<usize>,
    },
}
#[derive(Clone, Debug, PartialEq)]
pub struct IndependentSource {
    pub name: String,
    pub line: usize,
    pub target: SourceTarget,
    pub definition: SourceDefinition,
}
#[derive(Clone, Debug)]
pub struct ImportedCircuit {
    pub network: Network,
    nodes: Vec<NodeName>,
    sources: Vec<IndependentSource>,
}
impl ImportedCircuit {
    pub fn nodes(&self) -> &[NodeName] {
        &self.nodes
    }
    pub fn sources(&self) -> &[IndependentSource] {
        &self.sources
    }
    fn target(&self, target: &SourceTarget) -> crate::Result<Vec<(usize, f64)>> {
        match target {
            SourceTarget::VoltageBranch { element_index } => {
                if !matches!(
                    self.network.elements.get(*element_index),
                    Some(Element::VoltageSource { .. })
                ) {
                    return Err(Error::InvalidInput(
                        "imported voltage source branch changed".into(),
                    ));
                }
                Ok(vec![(self.network.branch_equation(*element_index)?, 1.)])
            }
            SourceTarget::CurrentInjection { positive, negative } => {
                if positive == negative
                    || positive
                        .iter()
                        .chain(negative)
                        .any(|i| *i >= self.network.node_count)
                {
                    return Err(Error::InvalidInput(
                        "imported current source nodes changed".into(),
                    ));
                }
                let mut terms = Vec::new();
                if let Some(i) = positive {
                    terms.push((*i, -1.));
                }
                if let Some(i) = negative {
                    terms.push((*i, 1.));
                }
                Ok(terms)
            }
        }
    }
    fn validate(&self) -> crate::Result<()> {
        self.network.validate()?;
        if self.network.node_count != self.nodes.len() {
            return Err(Error::Dimension);
        }
        Ok(())
    }
    pub fn dc_rhs(&self) -> crate::Result<Vec<f64>> {
        self.validate()?;
        let mut values = vec![0.; self.network.dimension()];
        for source in &self.sources {
            for (i, sign) in self.target(&source.target)? {
                values[i] += sign * source.definition.dc;
            }
        }
        crate::finite(&values)?;
        Ok(values)
    }
    /// Linear AC peak cosine phasors. AC does not create a transient/HB source.
    pub fn ac_rhs(&self) -> crate::Result<Vec<Complex64>> {
        self.validate()?;
        let mut values = vec![Complex64::default(); self.network.dimension()];
        for source in &self.sources {
            if let Some(ac) = source.definition.ac {
                let value = Complex64::from_polar(ac.peak_magnitude, ac.phase_degrees.to_radians());
                for (i, sign) in self.target(&source.target)? {
                    values[i] += sign * value;
                }
            }
        }
        if values
            .iter()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(Error::NonFinite);
        }
        Ok(values)
    }
    /// Actual periodic waveforms: SIN offset plus -j*peak/2 at positive
    /// frequency. Explicit DC is operating-point metadata when SIN is present.
    pub fn hb_rhs(&self, lattice: &Lattice) -> crate::Result<Spectrum> {
        self.validate()?;
        let mut spectrum = Spectrum::zeros(self.network.dimension(), lattice)?;
        let modes = lattice.modes()?;
        let frequencies = lattice.frequencies_hz()?;
        let dc = vec![0; lattice.orders.len()];
        for source in &self.sources {
            let offset = source
                .definition
                .sine
                .map_or(source.definition.dc, |s| s.offset);
            let target = self.target(&source.target)?;
            for (i, sign) in &target {
                let previous: Complex64 = spectrum.get(lattice, *i, &dc)?.into();
                spectrum.set(
                    lattice,
                    *i,
                    &dc,
                    Fourier::from(previous + Complex64::new(*sign * offset, 0.)),
                )?;
            }
            if let Some(sine) = source.definition.sine {
                let matches = frequencies
                    .iter()
                    .enumerate()
                    .filter(|(_, f)| (**f - sine.frequency_hz).abs() <= 1e-12 * sine.frequency_hz)
                    .map(|(i, _)| i)
                    .collect::<Vec<_>>();
                if matches.len() != 1 {
                    return Err(Error::Unsupported(format!(
                        "source {} frequency absent or ambiguous in retained HB lattice",
                        source.name
                    )));
                }
                let mode = &modes[matches[0]];
                for (i, sign) in &target {
                    let previous: Complex64 = spectrum.get(lattice, *i, mode)?.into();
                    spectrum.set(
                        lattice,
                        *i,
                        mode,
                        Fourier::from(
                            previous + Complex64::new(0., -*sign * sine.peak_amplitude / 2.),
                        ),
                    )?;
                }
            }
        }
        Ok(spectrum)
    }
}
impl TimeSource for ImportedCircuit {
    fn value(&self, time_s: f64, out: &mut [f64]) -> crate::Result<()> {
        self.validate()?;
        if !time_s.is_finite() || time_s < 0. {
            return Err(Error::InvalidInput("nonnegative finite source time".into()));
        }
        if out.len() != self.network.dimension() {
            return Err(Error::Dimension);
        }
        out.fill(0.);
        for source in &self.sources {
            let value = if let Some(s) = source.definition.sine {
                let phase = std::f64::consts::TAU * s.frequency_hz * time_s;
                if !phase.is_finite() {
                    return Err(Error::NonFinite);
                }
                s.offset + s.peak_amplitude * phase.sin()
            } else {
                source.definition.dc
            };
            for (i, sign) in self.target(&source.target)? {
                out[i] += sign * value;
            }
        }
        crate::finite(out)
    }
}

/// SPICE engineering suffixes are case-insensitive: M is milli, MEG is mega,
/// MIL is25.4 micrometres. Optional recognized unit letters are annotations;
/// e.g. `1MHz` retains SPICE's milli meaning, not the SI uppercase-M meaning.
pub fn parse_number(text: &str) -> std::result::Result<f64, String> {
    let bad = || format!("finite literal with an admitted SPICE suffix required: {text}");
    if text.is_empty() || text.len() > 128 || !text.is_ascii() {
        return Err(bad());
    }
    let bytes = text.as_bytes();
    let mut i = usize::from(matches!(bytes.first(), Some(b'+' | b'-')));
    let mut digits = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
        digits += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        return Err(bad());
    }
    if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
        i += 1;
        if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if start == i {
            return Err(bad());
        }
    }
    let literal = &text[..i];
    let suffix = text[i..].to_ascii_lowercase();
    let (factor, tail) = if ["ohm", "ohms", "h", "v", "a", "hz", "s"].contains(&suffix.as_str()) {
        (1., "")
    } else if let Some(t) = suffix.strip_prefix("meg") {
        (1e6, t)
    } else if let Some(t) = suffix.strip_prefix("mil") {
        (25.4e-6, t)
    } else if suffix.is_empty() {
        (1., "")
    } else {
        let factor = match suffix.as_bytes()[0] {
            b't' => 1e12,
            b'g' => 1e9,
            b'k' => 1e3,
            b'm' => 1e-3,
            b'u' => 1e-6,
            b'n' => 1e-9,
            b'p' => 1e-12,
            b'f' => 1e-15,
            _ => return Err(bad()),
        };
        (factor, &suffix[1..])
    };
    if !["", "ohm", "ohms", "f", "h", "v", "a", "hz", "s"].contains(&tail) {
        return Err(bad());
    }
    let value = literal.parse::<f64>().map_err(|_| bad())?;
    let mantissa = literal.split(['e', 'E']).next().unwrap_or(literal);
    let was_nonzero = mantissa.bytes().any(|b| matches!(b, b'1'..=b'9'));
    let scaled = value * factor;
    if !value.is_finite() || !scaled.is_finite() || (was_nonzero && (value == 0. || scaled == 0.)) {
        return Err(bad());
    }
    Ok(scaled)
}

fn identifier(text: &str) -> bool {
    !text.is_empty()
        && text.len() <= 128
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'+' | b'-'))
}
fn number(line: &LogicalLine, text: &str) -> Result<f64> {
    parse_number(text).map_err(|message| diagnostic(line, DiagnosticCode::Value, message))
}
fn source(line: &LogicalLine, tokens: &[String]) -> Result<SourceDefinition> {
    let mut dc = None;
    let mut ac = None;
    let mut sine = None;
    let mut i = 0;
    while i < tokens.len() {
        let token = tokens[i].to_ascii_uppercase();
        match token.as_str() {
            "DC" => {
                if dc.is_some() || i + 1 >= tokens.len() {
                    return Err(diagnostic(
                        line,
                        DiagnosticCode::Syntax,
                        "one explicit DC value required",
                    ));
                }
                dc = Some(number(line, &tokens[i + 1])?);
                i += 2;
            }
            "AC" => {
                if ac.is_some() || i + 1 >= tokens.len() {
                    return Err(diagnostic(
                        line,
                        DiagnosticCode::Syntax,
                        "one AC magnitude and optional phase required",
                    ));
                }
                let magnitude = number(line, &tokens[i + 1])?;
                if magnitude < 0. {
                    return Err(diagnostic(
                        line,
                        DiagnosticCode::Value,
                        "AC peak magnitude must be nonnegative",
                    ));
                }
                i += 2;
                let phase = if i < tokens.len()
                    && !matches!(tokens[i].to_ascii_uppercase().as_str(), "DC" | "AC" | "SIN")
                {
                    let p = number(line, &tokens[i])?;
                    i += 1;
                    p
                } else {
                    0.
                };
                ac = Some(AcSource {
                    peak_magnitude: magnitude,
                    phase_degrees: phase,
                });
            }
            "SIN" => {
                if sine.is_some() || tokens.get(i + 1).map(String::as_str) != Some("(") {
                    return Err(diagnostic(
                        line,
                        DiagnosticCode::Syntax,
                        "one parenthesized SIN waveform required",
                    ));
                }
                if i + 5 >= tokens.len() || tokens[i + 5] != ")" {
                    return Err(diagnostic(
                        line,
                        DiagnosticCode::Unsupported,
                        "only SIN(offset peak frequency) is implemented; delay/damping/phase must not be approximated",
                    ));
                }
                let offset = number(line, &tokens[i + 2])?;
                let peak_amplitude = number(line, &tokens[i + 3])?;
                let frequency_hz = number(line, &tokens[i + 4])?;
                if frequency_hz <= 0. || !(std::f64::consts::TAU * frequency_hz).is_finite() {
                    return Err(diagnostic(
                        line,
                        DiagnosticCode::Value,
                        "finite positive SIN frequency required",
                    ));
                }
                sine = Some(SinSource {
                    offset,
                    peak_amplitude,
                    frequency_hz,
                });
                i += 6;
            }
            _ => {
                if i != 0 || dc.is_some() {
                    return Err(diagnostic(
                        line,
                        DiagnosticCode::Unsupported,
                        "unsupported source waveform/parameter",
                    ));
                }
                if tokens[i]
                    .as_bytes()
                    .first()
                    .is_some_and(u8::is_ascii_alphabetic)
                {
                    return Err(diagnostic(
                        line,
                        DiagnosticCode::Unsupported,
                        "unsupported source waveform; only numeric DC, AC and SIN are implemented",
                    ));
                }
                dc = Some(number(line, &tokens[i])?);
                i += 1;
            }
        }
    }
    if dc.is_none() && ac.is_none() && sine.is_none() {
        return Err(diagnostic(
            line,
            DiagnosticCode::Syntax,
            "explicit source definition required",
        ));
    }
    Ok(SourceDefinition {
        dc: dc.unwrap_or_else(|| sine.map_or(0., |s| s.offset)),
        ac,
        sine,
    })
}
/// Standard SPICE title-line input. Use `parse_without_title` explicitly for a
/// fragment whose first physical line is an executable component record.
pub fn parse(text: &str) -> Result<NetlistIr> {
    parse_inner(text, true)
}
pub fn parse_without_title(text: &str) -> Result<NetlistIr> {
    parse_inner(text, false)
}
fn parse_inner(text: &str, title_line: bool) -> Result<NetlistIr> {
    if text.len() > 4 * 1024 * 1024 || !text.is_ascii() {
        return Err(SpiceError {
            line: 0,
            end_line: 0,
            code: DiagnosticCode::Budget,
            message: "bounded ASCII netlist required".into(),
            record: String::new(),
        });
    }
    let mut physical = text.lines().enumerate();
    let title = if title_line {
        physical
            .next()
            .map(|(_, s)| s.trim().to_string())
            .ok_or_else(|| SpiceError {
                line: 1,
                end_line: 1,
                code: DiagnosticCode::Syntax,
                message: "SPICE title line required".into(),
                record: String::new(),
            })?
    } else {
        String::new()
    };
    let mut logical: Vec<LogicalLine> = Vec::new();
    for (index, line) in physical {
        if index >= 16384 {
            return Err(SpiceError {
                line: index + 1,
                end_line: index + 1,
                code: DiagnosticCode::Budget,
                message: "line budget exceeded".into(),
                record: String::new(),
            });
        }
        let line = line.trim();
        if line.is_empty() || line.starts_with('*') {
            continue;
        }
        let end = line.find([';', '$']).unwrap_or(line.len());
        let line = line[..end].trim();
        if line.is_empty() {
            continue;
        }
        if let Some(continued) = line.strip_prefix('+') {
            let Some(previous) = logical.last_mut() else {
                return Err(SpiceError {
                    line: index + 1,
                    end_line: index + 1,
                    code: DiagnosticCode::Syntax,
                    message: "continuation has no preceding record".into(),
                    record: line.into(),
                });
            };
            previous.text.push(' ');
            previous.text.push_str(continued.trim());
            previous.last = index + 1;
            if previous.text.len() > 8192 {
                return Err(diagnostic(
                    previous,
                    DiagnosticCode::Budget,
                    "logical record budget exceeded",
                ));
            }
        } else {
            logical.push(LogicalLine {
                first: index + 1,
                last: index + 1,
                text: line.into(),
            });
        }
    }
    let mut nodes: Vec<NodeName> = Vec::new();
    let mut node_ids = BTreeMap::<String, usize>::new();
    let mut names = BTreeSet::new();
    let mut devices = Vec::new();
    let mut ended = false;
    for line in &logical {
        if ended {
            return Err(diagnostic(
                line,
                DiagnosticCode::Syntax,
                "executable content after .end",
            ));
        }
        let mut normalized = String::with_capacity(line.text.len());
        for c in line.text.chars() {
            if matches!(c, '(' | ')' | ',') {
                normalized.push(' ');
                if c != ',' {
                    normalized.push(c);
                }
                normalized.push(' ');
            } else {
                normalized.push(c);
            }
        }
        let tokens = normalized
            .split_whitespace()
            .map(str::to_string)
            .collect::<Vec<_>>();
        if tokens.is_empty() {
            continue;
        }
        if tokens[0].eq_ignore_ascii_case(".end") {
            if tokens.len() != 1 {
                return Err(diagnostic(
                    line,
                    DiagnosticCode::Syntax,
                    ".end has no parameters",
                ));
            }
            ended = true;
            continue;
        }
        let name = &tokens[0];
        let first = name.as_bytes()[0].to_ascii_uppercase();
        if name.starts_with('.') || !matches!(first, b'R' | b'C' | b'L' | b'V' | b'I') {
            return Err(diagnostic(
                line,
                DiagnosticCode::Unsupported,
                "record is outside the elementary R/C/L/V/I import contract",
            ));
        }
        if !identifier(name) || tokens.len() < 4 {
            return Err(diagnostic(
                line,
                DiagnosticCode::Syntax,
                "component name, two nodes and explicit value required",
            ));
        }
        if !names.insert(name.to_ascii_lowercase()) {
            return Err(diagnostic(
                line,
                DiagnosticCode::Duplicate,
                "duplicate case-insensitive component name",
            ));
        }
        let mut terminals = [None, None];
        for (position, node) in tokens[1..3].iter().enumerate() {
            if !identifier(node) {
                return Err(diagnostic(
                    line,
                    DiagnosticCode::Syntax,
                    "unsupported node name",
                ));
            }
            if node == "0" {
                continue;
            }
            let key = node.to_ascii_lowercase();
            let index = if let Some(i) = node_ids.get(&key) {
                let node_name = &mut nodes[*i];
                if !node_name.aliases.contains(node) {
                    node_name.aliases.push(node.clone());
                }
                *i
            } else {
                if nodes.len() >= 64 {
                    return Err(diagnostic(
                        line,
                        DiagnosticCode::Budget,
                        "canonical node budget exceeded",
                    ));
                }
                let i = nodes.len();
                nodes.push(NodeName {
                    name: node.clone(),
                    aliases: vec![node.clone()],
                });
                node_ids.insert(key, i);
                i
            };
            terminals[position] = Some(index);
        }
        if terminals[0] == terminals[1] {
            return Err(diagnostic(
                line,
                DiagnosticCode::Value,
                "distinct source/component terminals required",
            ));
        }
        let kind = if matches!(first, b'R' | b'C' | b'L') {
            if tokens.len() != 4 {
                return Err(diagnostic(
                    line,
                    DiagnosticCode::Unsupported,
                    "element model/temperature/initial-condition parameters are unsupported",
                ));
            }
            let value = number(line, &tokens[3])?;
            if value <= 0. {
                return Err(diagnostic(
                    line,
                    DiagnosticCode::Value,
                    "positive passive SI value required",
                ));
            }
            match first {
                b'R' => DeviceKind::Resistor { ohms: value },
                b'C' => DeviceKind::Capacitor { farads: value },
                _ => DeviceKind::Inductor { henries: value },
            }
        } else {
            let source = source(line, &tokens[3..])?;
            if first == b'V' {
                DeviceKind::Voltage { source }
            } else {
                DeviceKind::Current { source }
            }
        };
        devices.push(Device {
            name: name.clone(),
            positive: terminals[0],
            negative: terminals[1],
            original_nodes: [tokens[1].clone(), tokens[2].clone()],
            kind,
            line: line.first,
            end_line: line.last,
        });
        if devices.len() > 1024 {
            return Err(diagnostic(
                line,
                DiagnosticCode::Budget,
                "element budget exceeded",
            ));
        }
    }
    if !ended {
        return Err(SpiceError {
            line: logical.last().map_or(1, |l| l.last),
            end_line: logical.last().map_or(1, |l| l.last),
            code: DiagnosticCode::Syntax,
            message: "explicit .end required".into(),
            record: logical.last().map_or_else(String::new, |l| l.text.clone()),
        });
    }
    if devices.is_empty() {
        return Err(SpiceError {
            line: 0,
            end_line: 0,
            code: DiagnosticCode::Value,
            message: "nonempty elementary circuit required".into(),
            record: String::new(),
        });
    }
    Ok(NetlistIr {
        title,
        nodes,
        devices,
    })
}
