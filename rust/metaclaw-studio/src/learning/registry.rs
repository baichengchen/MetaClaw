//! Executable method registry and `invokeMethod`, ported from `rf-methods.mjs`.
use super::engine::{self, Circuit, FilterSpec, Kind};
use super::json::{finite_tree, js_integer_text, num, obj, split_intermediates, strs};
use super::samples::{self, LineInput, PhaseInput, PowerInput, StubInput, TwoPortInput, WilkinsonInput};
use serde_json::{Map, Value};
use std::f64::consts::{LN_10, PI};
use std::sync::OnceLock;

pub const METHOD_VERSION: &str = engine::VERSION;
pub const PHASE_METHOD_VERSION: &str = "6.1.0";
pub const REACTIVE_MATCH_METHOD_VERSION: &str = "6.2.0";
pub const STUB_METHOD_VERSION: &str = "6.3.0";
pub const POWER_METHOD_VERSION: &str = "6.4.0";
pub const DIVIDER_METHOD_VERSION: &str = "6.5.0";

#[derive(Clone, Copy, Debug)]
pub struct Source {
    pub title: &'static str,
    pub url: &'static str,
}
#[derive(Clone, Copy, Debug)]
pub struct Equation {
    pub id: &'static str,
    pub text: &'static str,
    pub source: Source,
}
#[derive(Clone, Debug)]
pub enum FieldKind {
    Number { initial: Option<f64>, display_scale: f64, display_unit: &'static str, nullable: bool },
    Choice { initial: &'static str, options: Vec<(&'static str, &'static str)> },
}
#[derive(Clone, Debug)]
pub struct Field {
    pub key: &'static str,
    pub label: &'static str,
    pub unit: &'static str,
    pub dimension: &'static str,
    pub kind: FieldKind,
}
#[derive(Clone, Debug)]
pub struct Method {
    pub id: &'static str,
    pub version: &'static str,
    pub title: &'static str,
    pub category: &'static str,
    pub inputs: Vec<Field>,
    pub equations: Vec<Equation>,
    pub domain: Vec<&'static str>,
}
impl Field {
    pub fn value(&self) -> Value {
        let mut m = Map::new();
        m.insert("key".into(), self.key.into());
        m.insert("label".into(), self.label.into());
        match &self.kind {
            FieldKind::Number { initial, display_scale, display_unit, nullable } => {
                m.insert("unit".into(), self.unit.into());
                m.insert("dimension".into(), self.dimension.into());
                m.insert("initial".into(), initial.map_or(Value::Null, num));
                m.insert("displayScale".into(), num(*display_scale));
                m.insert("displayUnit".into(), (*display_unit).into());
                if *nullable {
                    m.insert("nullable".into(), true.into());
                }
            }
            FieldKind::Choice { initial, options } => {
                m.insert("initial".into(), (*initial).into());
                m.insert(
                    "options".into(),
                    Value::Array(options.iter().map(|(id, label)| strs(&[*id, *label])).collect()),
                );
                m.insert("unit".into(), "1".into());
                m.insert("dimension".into(), "enumeration".into());
            }
        }
        Value::Object(m)
    }
    pub fn initial(&self) -> Value {
        match &self.kind {
            FieldKind::Number { initial, .. } => initial.map_or(Value::Null, num),
            FieldKind::Choice { initial, .. } => (*initial).into(),
        }
    }
}
impl Method {
    pub fn value(&self) -> Value {
        obj([
            ("id", self.id.into()),
            ("version", self.version.into()),
            ("title", self.title.into()),
            ("category", self.category.into()),
            ("inputs", Value::Array(self.inputs.iter().map(Field::value).collect())),
            (
                "equations",
                Value::Array(
                    self.equations
                        .iter()
                        .map(|e| {
                            obj([
                                ("id", e.id.into()),
                                ("text", e.text.into()),
                                ("source", obj([("title", e.source.title.into()), ("url", e.source.url.into())])),
                            ])
                        })
                        .collect(),
                ),
            ),
            ("domain", strs(&self.domain)),
            ("implementation_level", "EXECUTABLE_ANALYTICAL".into()),
            ("calculation_binding", "invokeMethod".into()),
            ("physical_qualified", false.into()),
        ])
    }
    pub fn field(&self, key: &str) -> Option<&Field> {
        self.inputs.iter().find(|f| f.key == key)
    }
}

const fn source(title: &'static str, url: &'static str) -> Source {
    Source { title, url }
}
const LADDER: Source = source("Qucs technical manual: ladder synthesis", "https://qucs.sourceforge.net/tech/node96.html");
const CHEBYSHEV: Source = source("SciPy: Chebyshev-I analog prototype", "https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.cheb1ap.html");
const MASK: Source = source("SciPy: Butterworth order selection", "https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.buttord.html");
const MATCH: Source = source("MIT 6.013, §14.6: impedance matching", "https://web.mit.edu/6.013_book/www/chapter14/14.6.html");
const LINE: Source = source("MIT 6.013, §14.1: distributed lines", "https://web.mit.edu/6.013_book/www/chapter14/14.1.html");
const CIRCUIT: Source = source("ngspice manual: linear circuit elements", "https://ngspice.sourceforge.io/docs.html");
const ATTENUATOR: Source = source("Lessons in Electric Circuits: matched T and π attenuators", "https://www.allaboutcircuits.com/textbook/semiconductors/chpt-1/attenuators/");
const GAIN: Source = source("Michael Steer: Microwave and RF Design V, §2.3 Amplifier Gain Definitions", "https://eng.libretexts.org/Bookshelves/Electrical_Engineering/Electronics/Microwave_and_RF_Design_V:_Amplifiers_and_Oscillators_(Steer)/02:_Linear_Amplifiers/2.03:_Amplifier_Gain_Definitions");
const STABILITY: Source = source("Michael Steer: Microwave and RF Design V, §2.6 Amplifier Stability", "https://eng.libretexts.org/Bookshelves/Electrical_Engineering/Electronics/Microwave_and_RF_Design_V:_Amplifiers_and_Oscillators_(Steer)/02:_Linear_Amplifiers/2.06:_Amplifier_Stability");
const POWER: Source = source("Keysight 5989-7293: Making Power-Added Efficiency Measurements", "https://www.keysight.com/us/en/assets/7018-01656/application-notes/5989-7293.pdf");
const DIVIDER: Source = source("Jim Stiles, KU EECS723: Wilkinson Divider Even and Odd Mode Analysis (2009)", "https://www.ittc.ku.edu/~jstiles/723/handouts/Wilkinson%20Divider%20Even%20and%20Odd%20Mode%20Analysis.pdf");

#[allow(clippy::too_many_arguments)]
fn number_scaled(key: &'static str, label: &'static str, unit: &'static str, dimension: &'static str, initial: Option<f64>, display_scale: f64, display_unit: &'static str, nullable: bool) -> Field {
    Field { key, label, unit, dimension, kind: FieldKind::Number { initial, display_scale, display_unit, nullable } }
}
fn number(key: &'static str, label: &'static str, unit: &'static str, dimension: &'static str, initial: f64) -> Field {
    number_scaled(key, label, unit, dimension, Some(initial), 1.0, unit, false)
}
fn choice(key: &'static str, label: &'static str, initial: &'static str, options: &[(&'static str, &'static str)]) -> Field {
    Field { key, label, unit: "1", dimension: "enumeration", kind: FieldKind::Choice { initial, options: options.to_vec() } }
}
fn family() -> Field {
    choice("family", "Response family", "butterworth", &[("butterworth", "Butterworth"), ("chebyshev1", "Chebyshev I")])
}
fn resistance() -> Field {
    number("rOhm", "Source resistance", "ohm", "resistance", 50.0)
}
fn freq(key: &'static str, label: &'static str, initial: f64) -> Field {
    number_scaled(key, label, "Hz", "frequency", Some(initial), 1e9, "GHz", false)
}
fn q_field() -> Field {
    number_scaled("q", "Fixed ESR Q (blank = ideal)", "1", "dimensionless", None, 1.0, "1", true)
}
fn complex_fields(key: &'static str, label: &'static str, re: f64, out: &mut Vec<Field>) {
    let (kr, ki): (&'static str, &'static str) = match key {
        "s11" => ("s11Re", "s11Im"),
        "s21" => ("s21Re", "s21Im"),
        "s12" => ("s12Re", "s12Im"),
        "s22" => ("s22Re", "s22Im"),
        "gammaSource" => ("gammaSourceRe", "gammaSourceIm"),
        "gammaLoad" => ("gammaLoadRe", "gammaLoadIm"),
        "h0" => ("h0Re", "h0Im"),
        _ => ("h1Re", "h1Im"),
    };
    let (lr, li): (&'static str, &'static str) = match label {
        "S11" => ("S11 real", "S11 imaginary"),
        "S21" => ("S21 real", "S21 imaginary"),
        "S12" => ("S12 real", "S12 imaginary"),
        "S22" => ("S22 real", "S22 imaginary"),
        "Source reflection ΓS" => ("Source reflection ΓS real", "Source reflection ΓS imaginary"),
        "Load reflection ΓL" => ("Load reflection ΓL real", "Load reflection ΓL imaginary"),
        "State 0 transmission H0" => ("State 0 transmission H0 real", "State 0 transmission H0 imaginary"),
        _ => ("State 1 transmission H1 real", "State 1 transmission H1 imaginary"),
    };
    out.push(number(kr, lr, "1", "dimensionless", re));
    out.push(number(ki, li, "1", "dimensionless", 0.0));
}
const fn eq(id: &'static str, text: &'static str, source: Source) -> Equation {
    Equation { id, text, source }
}
const EQUATIONS: [Equation; 8] = [
    eq("prototype.butterworth", "gₖ = 2 sin[(2k − 1)π / (2N)]", LADDER),
    eq("prototype.chebyshev", "ε = √(10^(Rp/10) − 1); η = asinh(1/ε); γ = sinh(η/N); aₖ = sin[(2k−1)π/(2N)]; g₁ = 2a₁/γ; gₖ = 4aₖ₋₁aₖ / [(γ² + sin²((k−1)π/N))gₖ₋₁]. Even N: Rload/Rsource = coth²(η/2).", CHEBYSHEV),
    eq("transform.lp", "ωc = 2πfc; series L = Rg/ωc; shunt C = g/(Rωc).", LADDER),
    eq("transform.hp", "sLP = ωc/s; series C = 1/(Rgωc); shunt L = R/(gωc).", source("SciPy: low-pass to high-pass", "https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.lp2hp.html")),
    eq("transform.bp", "B = ω₂ − ω₁; ω₀ = √(ω₁ω₂). Series LC: L = Rg/B, C = B/(Rgω₀²). Shunt parallel LC: L = RB/(gω₀²), C = g/(RB).", source("SciPy: low-pass to band-pass", "https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.lp2bp.html")),
    eq("transform.bs", "Series parallel LC: L = RgB/ω₀², C = 1/(RgB). Shunt series LC: L = R/(gB), C = gB/(Rω₀²).", source("SciPy: low-pass to band-stop", "https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.lp2bs.html")),
    eq("network.power-waves", "Dₙ = A Rload + B + C Rsource Rload + D Rsource; S21 = 2√(Rsource Rload)/Dₙ. Series Z: [1 Z; 0 1]; shunt Y: [1 0; Y 1]. Matrices multiply in circuit order.", source("scikit-rf: network conventions", "https://scikit-rf.readthedocs.io/en/latest/tutorials/Networks.html")),
    eq("loss.fixed-esr", "ZL = rL + jωL; ZC = rC − j/(ωC); rL = ωref L/Q; rC = 1/(ωref C Q). These resistances stay constant during the sweep.", CIRCUIT),
];
fn definition(id: &'static str, title: &'static str, category: &'static str, inputs: Vec<Field>, equations: Vec<Equation>, domain: &[&'static str], version: &'static str) -> Method {
    Method { id, version, title, category, inputs, equations, domain: domain.to_vec(), }
}
fn build() -> Vec<Method> {
    let mut active = vec![freq("fHz", "Sample frequency", 1e9), number("z0Ohm", "Common real reference impedance", "ohm", "resistance", 50.0)];
    for (key, label, re) in [("s11", "S11", 0.0), ("s21", "S21", 2.0), ("s12", "S12", 0.1), ("s22", "S22", 0.0), ("gammaSource", "Source reflection ΓS", 0.0), ("gammaLoad", "Load reflection ΓL", 0.0)] {
        complex_fields(key, label, re, &mut active);
    }
    let mut phase = vec![freq("fHz", "Common sample frequency", 60e9), number("z0Ohm", "Common real reference impedance", "ohm", "resistance", 50.0)];
    complex_fields("h0", "State 0 transmission H0", 0.5, &mut phase);
    complex_fields("h1", "State 1 transmission H1", -0.5, &mut phase);
    phase.push(choice("referencePlanes", "Reference-plane agreement", "same_declared_planes", &[("same_declared_planes", "Both states use the same declared planes"), ("different_or_unknown", "Different or unknown planes — unsupported")]));
    let mut mask_equations = vec![eq("mask.order", "Qm = (10^(As/10)−1)/(10^(Ap/10)−1). Butterworth N = ceil[ln Qm/(2 ln(fs/fp))], fc = fp/(10^(Ap/10)−1)^(1/(2N)). Chebyshev N = ceil[acosh(√Qm)/acosh(fs/fp)], fc = fp, Rp = Ap.", MASK)];
    mask_equations.extend(EQUATIONS);
    vec![
        definition("filter.ladder", "LC ladder synthesis", "Filters", vec![family(), choice("type", "Transformation", "lp", &[("lp", "Low-pass"), ("hp", "High-pass"), ("bp", "Band-pass"), ("bs", "Band-stop")]), number("order", "Prototype order", "1", "integer", 5.0), resistance(), freq("f1Hz", "Cutoff / lower band edge", 1e9), freq("f2Hz", "Upper band edge (band types)", 2e9), number("rippleDb", "Chebyshev passband ripple", "dB", "power_ratio_db", 0.5), q_field()], EQUATIONS.to_vec(), &["Orders 1–9; Butterworth or Chebyshev I.", "Series-first ladder, real positive terminations. Even Chebyshev retains its unequal load.", "Ideal lumped elements or explicitly constant ESR; no process binding."], METHOD_VERSION),
        definition("filter.lowpass-mask", "Order from a low-pass mask", "Filters", vec![family(), resistance(), freq("fpHz", "Passband check frequency", 0.6e9), freq("fsHz", "Stopband check frequency", 2e9), number("apDb", "Maximum pass loss", "dB", "power_ratio_db", 1.0), number("asDb", "Minimum stop loss", "dB", "power_ratio_db", 25.0), q_field()], mask_equations, &["fs > fp > 0; As > Ap > 0. Unsupported orders are rejected, never clamped.", "Verdict covers two specified frequencies with 1e−9 dB arithmetic tolerance, not a continuous-band certificate."], METHOD_VERSION),
        definition("matching.l-network", "Real-resistance L match", "Matching", vec![number("sourceR", "Source resistance", "ohm", "resistance", 50.0), number("loadR", "Load resistance", "ohm", "resistance", 200.0), freq("fHz", "Match frequency", 1e9), choice("kind", "Topology", "lowpass", &[("lowpass", "Low-pass"), ("highpass", "High-pass")])], vec![eq("matching.l", "Q = √(Rhigh/Rlow−1); |Xs| = Q Rlow; |Bp| = Q/Rhigh. Put the shunt at the high-resistance side. Low-pass: L = Xs/ω, C = Bp/ω. High-pass: C = −1/(ωXs), L = −1/(ωBp).", MATCH), EQUATIONS[6]], &["Real positive source and load only; single-frequency ideal match.", "Equal source and load need no added reactive elements."], METHOD_VERSION),
        definition("line.lossless", "Lossless transmission line", "Lines", vec![number("z0", "Characteristic impedance", "ohm", "resistance", 50.0), number("loadRe", "Load resistance", "ohm", "resistance", 75.0), number("loadIm", "Load reactance", "ohm", "reactance", 20.0), number_scaled("lengthM", "Line length", "m", "length", Some(0.001), 0.001, "mm", false), number("epsilonEff", "Assumed effective permittivity", "1", "dimensionless", 4.0), freq("fHz", "Frequency", 60e9), number("sourceR", "Source resistance", "ohm", "resistance", 50.0)], vec![eq("line.input", "β = 2πf√εeff/c; θ = βℓ. A = D = cos θ, B = jZ₀ sin θ, C = j sin θ/Z₀; Zin = (A Zload+B)/(C Zload+D); Γ = (Zin−Rsource)/(Zin+Rsource).", LINE), eq("line.delay", "λg = c/(f√εeff); delay = ℓ√εeff/c; electrical length = θ × 180/π degrees.", LINE)], &["Lossless uniform quasi-TEM assumption; effective permittivity is user-supplied, not an admitted material stack.", "Nonnegative length and positive load resistance; finite complex reactance."], METHOD_VERSION),
        definition("resonator.lc", "Ideal LC resonance", "Resonators", vec![number_scaled("inductanceH", "Inductance", "H", "inductance", Some(1e-9), 1e-9, "nH", false), number_scaled("capacitanceF", "Capacitance", "F", "capacitance", Some(1e-12), 1e-12, "pF", false)], vec![eq("resonance.lc", "ω₀ = 1/√(LC); f₀ = ω₀/(2π).", CIRCUIT)], &["Positive finite L and C; ideal lumped resonance. No substrate, loss or self-resonance model."], METHOD_VERSION),
        definition("attenuator.matched-resistive", "Matched resistive attenuator", "Attenuators", vec![choice("topology", "Resistor topology", "t", &[("t", "T"), ("pi", "π")]), number("attenuationDb", "Nominal matched attenuation", "dB", "power_ratio_db", 10.0), number("rOhm", "Equal source and load resistance", "ohm", "resistance", 50.0), freq("fHz", "Reference frequency", 1e9)], vec![eq("attenuator.ratio", "K = 10^(A/20), a = ln K. T: each series R = Z₀(K−1)/(K+1) = Z₀ tanh(a/2); shunt R = 2Z₀K/(K²−1) = Z₀/sinh(a).", ATTENUATOR), eq("attenuator.pi", "π: each shunt R = Z₀(K+1)/(K−1) = Z₀/tanh(a/2); series R = Z₀(K²−1)/(2K) = Z₀ sinh(a). A = 0 uses an explicit through circuit.", ATTENUATOR), EQUATIONS[6]], &["Equal real positive source and load resistances; attenuation 0–120 dB.", "Ideal frequency-independent resistors; the frequency axis is an analytical assumption, not a broadband process qualification.", "No resistor parasitics, process mapping, noise, temperature or power rating. Edits can change both attenuation and matching."], METHOD_VERSION),
        definition("active.two-port-sample", "Two-port gain and stability", "Active networks", active, vec![
            eq("active.transducer-gain", "GT = (1−|ΓS|²)|S21|²(1−|ΓL|²) / |(1−S11ΓS)(1−S22ΓL)−S12S21ΓSΓL|²; GT,dB = 10 log10 GT.", GAIN),
            eq("active.rollett", "Δ = S11S22−S12S21; K = (1−|S11|²−|S22|²+|Δ|²)/(2|S12S21|). Unconditional criterion requires both K > 1 and |Δ| < 1. K alone is insufficient.", STABILITY),
            eq("active.mu", "μ = (1−|S11|²)/(|S22−conj(S11)Δ|+|S12S21|); μ′ = (1−|S22|²)/(|S11−conj(S22)Δ|+|S12S21|). Values > 1 satisfy the two-port unconditional criterion. At exactly zero coupling use |S11| < 1 and |S22| < 1.", STABILITY),
            eq("active.reference", "Zsource/load = Z₀(1+Γsource/load)/(1−Γsource/load). Sij maps incident wave j to outgoing wave i. Real-reference RMS power waves, exp(+jωt); all complex inputs must share this reference and frequency. Changing Z₀ does not renormalize the entered S matrix.", GAIN),
        ], &["Manual single-frequency small-signal S sample; defaults are an illustrative algebraic example, not measured or simulated device evidence.",
            "One common positive real Z₀; finite complex S values; strictly passive source and load with |Γ| < 1. No complex-reference or unequal-reference renormalization.",
            "Potentially unstable means the unconditional criterion failed, not observed oscillation. Broadband, internal, bias-point and large-signal stability are not established.",
            "Near singular denominators and stability boundaries are explicitly unresolved with 64 × machine-epsilon arithmetic tolerance; this is not model uncertainty.",
            "No physical circuit topology, SPICE model, process mapping, RF qualification or model frequency-domain validity is inferred."], METHOD_VERSION),
        definition("phase.two-state-sample", "Two-state phase comparison", "Phase control", phase, vec![
            eq("phase.relative", "Relative phase = arg[H1 conj(H0)]. Binary error = wrap(relative phase − π), equivalently arg[−H1 conj(H0)], in (−π,π]. H is S21 at the same frequency, planes and real power-wave reference.", GAIN),
            eq("phase.validity", "If either |H| < 10⁻⁹, paired phase/error/amplitude imbalance are undefined. This fixed project evaluator threshold is not an error bound. Amplitude imbalance = 20(log10|H1| − log10|H0|); state insertion loss = −20log10|H|.", source("Supplied EQ15 and production phase_cell.phase_error / TRANSMISSION_FLOOR; power-wave network convention", "https://scikit-rf.readthedocs.io/en/latest/tutorials/Networks.html")),
        ], &["Manual analytical H0/H1 samples; defaults illustrate a minus-sign relation and are not device results.",
            "One frequency and positive real reference; shared planes are declared by the user, not established by this calculator.",
            "A disconnected or below-floor state has no usable paired phase; zero error is never inferred from missing transmission.",
            "No circuit, process geometry, group delay, switching timing, native provenance, physical phase or RF qualification."], PHASE_METHOD_VERSION),
        definition("matching.pi-t-reactive", "Reactive π / T matching", "Matching", vec![
            choice("topology", "Low-pass topology", "pi", &[("pi", "π: shunt C / series L / shunt C"), ("t", "T: series L / shunt C / series L")]),
            number("sourceR", "Source resistance", "ohm", "resistance", 50.0), number("loadR", "Load resistance", "ohm", "resistance", 200.0),
            freq("fHz", "Match frequency", 1e9), number("virtualRatio", "Virtual resistance ratio (> 1)", "1", "dimensionless", 2.0),
        ], vec![
            eq("matching.virtual-resistance", "Choose k > 1. π: Rv = min(RS,RL)/k; qS = √(RS/Rv−1), qL = √(RL/Rv−1). T: Rv = max(RS,RL)k; qS = √(Rv/RS−1), qL = √(Rv/RL−1). Rv is a calculation plane, not a resistor in the circuit.", source("Analog Devices: RF impedance matching, back-to-back L networks and virtual resistance", "https://www.analog.com/en/resources/technical-articles/radio-frequency-impedance-matching-calculations-and-simulations.html")),
            eq("matching.pi-t-lowpass", "ω = 2πf. π: CS = qS/(ωRS), L = Rv(qS+qL)/ω, CL = qL/(ωRL). T: LS = qS RS/ω, C = (qS+qL)/(ωRv), LL = qL RL/ω. These combine two real-resistance L matches; the emitted network is evaluated directly.", MATCH), EQUATIONS[6],
        ], &["Real positive source/load, finite positive frequency, strict k > 1; low-pass three-element π or T only.",
            "k specifies the virtual resistance. Section q values are transformation ratios, not component Q or a certified overall bandwidth.",
            "Equal terminations retain this chosen reactive network; the separate L method provides a through circuit when no matching network is needed.",
            "Ideal lossless lumped circuit only. Edits recompute actual response and can break the match. No complex-load synthesis, high-pass branch, stub, physical seed or process mapping."], REACTIVE_MATCH_METHOD_VERSION),
        definition("matching.single-shunt-stub", "Single shunt-stub match", "Matching", vec![
            freq("fHz", "Match frequency", 60e9), number("z0Ohm", "Common line / stub / source impedance", "ohm", "resistance", 50.0),
            number("loadReOhm", "Load resistance", "ohm", "resistance", 100.0), number("loadImOhm", "Load reactance", "ohm", "reactance", 25.0),
            choice("termination", "Stub termination", "short", &[("short", "Ideal short circuit"), ("open", "Ideal open circuit")]),
        ], vec![
            eq("stub.circle", "zL = ZL/Z0; ΓL = (zL−1)/(zL+1), ρ = |ΓL|. At a unit-conductance junction Re Γ = −ρ²; α = ±acos(−ρ), θ = (arg ΓL−α)/2 modulo π, measured from load toward source.", MATCH),
            eq("stub.admittance", "yline = (cos θ + j zL sin θ)/(zL cos θ + j sin θ). Add stub susceptance b = −Im yline: open b = tan θs; short b = −cot θs. Evaluate actual sin/cos admittances again and require yin ≈ 1 + j0.", MATCH),
        ], &["Manual passive complex load, positive real common Z0 and frequency; lossless uniform feed/stub with ideal open or short end.",
            "Both electrical-length branches in [0,π); lengths repeat every half wavelength. Frequency identifies the load sample; no propagation velocity or physical length is invented.",
            "Matched load needs no stub; purely reactive load has no finite lossless match to a real source. Numerically unresolved near-unit reflection and singular cases reject.",
            "Arithmetic residual tolerance is not a process tolerance, bandwidth, uncertainty certificate or RF requirement.",
            "Existing RLC graph/export cannot represent distributed stubs and a complex load: no circuit export, physical seed, process generator or native qualification."], STUB_METHOD_VERSION),
        definition("active.power-accounting", "Active power accounting", "Active networks", vec![
            freq("fHz", "Fundamental sample frequency", 60e9),
            number_scaled("pinW", "Accepted input fundamental power", "W", "power", Some(0.001), 0.001, "mW", false),
            number_scaled("poutW", "Delivered output fundamental power", "W", "power", Some(0.01), 0.001, "mW", false),
            number_scaled("pdcW", "Total absorbed DC power (all supplies)", "W", "power", Some(0.02), 0.001, "mW", false),
            choice("powerConvention", "RF power and reference-plane declaration", "accepted_fundamental_dut_boundary", &[
                ("accepted_fundamental_dut_boundary", "Accepted input / delivered output, fundamental at DUT boundary"),
                ("unresolved", "Available/incident powers or reference planes unresolved")]),
            choice("energyBoundary", "Energy-boundary declaration", "steady_state_no_other_power_inputs", &[
                ("steady_state_no_other_power_inputs", "Steady state, all DC supplies, no other power inputs"),
                ("unresolved", "Other inputs, supply total or steady state unresolved")]),
        ], vec![
            eq("active.operating-power-gain", "GP = Pout,1/Pin,1; GP,dB = 10 log10(Pout,1/Pin,1). Pin is accepted fundamental power at the DUT input, not source available or forward incident power.", GAIN),
            eq("active.power-efficiency", "ηDC = Pout,1/PDC; PAE = (Pout,1−Pin,1)/PDC. All powers are average watts; PDC sums absorbed power from all DC supplies. Multiply ratios by 100 for percent. Negative PAE is retained.", POWER),
            eq("active.energy-accounting", "Under declared steady state and no other power inputs, Pout,1 ≤ Pin,1 + PDC is necessary, not sufficient. The remainder includes unreported harmonic/other output and dissipation; it is not measured heat.", POWER),
        ], &["Manual analytical powers at one fundamental frequency and declared DUT input/output/DC boundaries; illustrative defaults are not measured or simulated evidence.",
            "Pin and Pout are nonnegative SI watts, PDC is strictly positive. Zero Pin leaves gain undefined; zero Pout has contextual null dB for negative infinity. Signed negative PAE is not clipped.",
            "Uses accepted fundamental input, delivered fundamental output and total absorbed DC. Available/incident input, mismatched planes, omitted supplies or unresolved steady state reject.",
            "The necessary energy inequality reports inconsistent inputs without guessing their cause. Efficiency above unity relative to DC alone is not sufficient to diagnose energy creation.",
            "No harmonic spectrum, nonlinear model, compression curve, P1dB, saturation, circuit generator, physical seed, measurement authentication or RF qualification."], POWER_METHOD_VERSION),
        definition("divider.equal-wilkinson", "Ideal equal Wilkinson three-port", "Dividers and combiners", vec![
            freq("designFrequencyHz", "Quarter-wave design frequency", 60e9), freq("fHz", "Evaluation frequency", 60e9),
            number("z0Ohm", "Common real port reference", "ohm", "resistance", 50.0),
            choice("referencePlanes", "Ideal reference-plane declaration", "ideal_junction_and_branch_ends", &[
                ("ideal_junction_and_branch_ends", "Combined junction and the two branch ends"),
                ("unresolved", "Other or unknown reference planes — unsupported")]),
        ], vec![
            eq("divider.topology", "Two equal lossless branches: Zb = sqrt(2) Z0; θ(f) = (π/2) f/f0. R23 = 2 Z0 bridges the output ends. No assumed physical length or process stack.", DIVIDER),
            eq("divider.modal", "With c=cosθ, s=sinθ, d=3c/sqrt(2)+j2s: S11=−c/(sqrt(2)d), S1e=2/d, See=c/(sqrt(2)d); Soo=−c/(c+j2sqrt(2)s). Then S12=S13=S1e/sqrt(2), S22=S33=(See+Soo)/2, S23=S32=(See−Soo)/2; reciprocal entries equal.", DIVIDER),
            eq("divider.power", "RMS waves: V_i = sqrt(Z0)(a_i+b_i), b=S a. Resistor loss = |V2−V3|²/(2Z0). At f0: S12=S13=−j/sqrt(2), all reflection/output-isolation terms zero. The ideal lines are lossless; unequal output excitations dissipate power in R23.", DIVIDER),
        ], &["Equal ideal Wilkinson topology only, three common positive real port references and explicitly declared junction/end reference planes.",
            "Positive f0 and f with 0 < f/f0 <= 4; identical nondispersive lossless branches. This is a lesson evaluation interval, not a physical device bandwidth.",
            "Full reciprocal three-port and reverse/output coupling are evaluated at the declared sample. Unit incident and coherent even/odd excitations are normalization examples, not measured powers or a resistor rating.",
            "All unused excitation ports are matched. Other loads require a separate multiport termination calculation; equal splitting does not mean the entire three-port is lossless.",
            "Explicit distributed topology is retained separately. Existing RLC circuit export and physicalSeed cannot represent it; no physical generator, RFIC substitution, native data, process loss, bandwidth or qualification."], DIVIDER_METHOD_VERSION),
    ]
}
pub fn registry() -> &'static [Method] {
    static REGISTRY: OnceLock<Vec<Method>> = OnceLock::new();
    REGISTRY.get_or_init(build)
}
pub fn find(id: &str) -> Option<&'static Method> {
    registry().iter().find(|m| m.id == id)
}

fn object<'a>(value: &'a Value, label: &str) -> Result<&'a Map<String, Value>, String> {
    value.as_object().ok_or_else(|| format!("{label} must be an object"))
}
fn exact_keys<'a>(value: &'a Value, keys: &[&str], label: &str) -> Result<&'a Map<String, Value>, String> {
    let m = object(value, label)?;
    if let Some(key) = m.keys().find(|k| !keys.contains(&k.as_str())) {
        return Err(format!("{label}: unsupported field {key}"));
    }
    Ok(m)
}
/// Defaults, enumerations and finite SI numbers, as `normalizedInputs`.
pub fn normalized_inputs(method: &Method, raw: &Value) -> Result<Map<String, Value>, String> {
    let keys: Vec<&str> = method.inputs.iter().map(|f| f.key).collect();
    let raw = exact_keys(raw, &keys, "inputs")?;
    let mut inputs = Map::new();
    for field in &method.inputs {
        let v = raw.get(field.key).cloned().unwrap_or_else(|| field.initial());
        match &field.kind {
            FieldKind::Choice { options, .. } => {
                if !options.iter().any(|(id, _)| v.as_str() == Some(*id)) {
                    return Err(format!("Unsupported {}", field.label));
                }
            }
            FieldKind::Number { nullable, .. } => {
                let ok = (*nullable && v.is_null()) || v.as_f64().is_some_and(f64::is_finite);
                if !ok {
                    return Err(format!("{} must be finite in {}", field.label, field.unit));
                }
            }
        }
        inputs.insert(field.key.into(), v);
    }
    Ok(inputs)
}

fn f(inputs: &Map<String, Value>, key: &str) -> f64 {
    inputs.get(key).and_then(Value::as_f64).unwrap_or(f64::NAN)
}
fn s<'a>(inputs: &'a Map<String, Value>, key: &str) -> &'a str {
    inputs.get(key).and_then(Value::as_str).unwrap_or("")
}
fn circuit_intermediates(c: &Circuit, mut intermediates: Map<String, Value>) -> Map<String, Value> {
    intermediates.insert("reference_frequency_hz".into(), num(c.f_ref));
    intermediates.insert("angular_reference_frequency_rad_s".into(), num(2.0 * PI * c.f_ref));
    intermediates.insert("source_resistance_ohm".into(), num(c.rs));
    intermediates.insert("load_resistance_ohm".into(), num(c.rl));
    intermediates.insert("load_ratio".into(), num(c.rl / c.rs));
    if let Some(p) = c.head.get("prototype") {
        intermediates.insert("prototype".into(), p.clone());
        let order = p.get("g").and_then(Value::as_array).map_or(0, Vec::len);
        intermediates.insert("prototype_order".into(), num(order as f64));
        intermediates.insert("realized_reactive_order".into(), num(c.parts.len() as f64));
        let spec = c.head.get("spec");
        let edge = |k: &str| spec.and_then(|s| s.get(k)).and_then(Value::as_f64).unwrap_or(f64::NAN);
        intermediates.insert("angular_bandwidth_rad_s".into(), num(2.0 * PI * (edge("f2Hz") - edge("f1Hz"))));
    }
    if let Some(q) = c.head.get("q") {
        intermediates.insert("matching_q".into(), q.clone());
    }
    intermediates
}
/// Builds the generated circuit (if any), result and method intermediates.
type Evaluation = (Option<Circuit>, Value, Map<String, Value>);
fn evaluate(method: &Method, inputs: &Map<String, Value>) -> Result<Evaluation, String> {
    let sample = |v: Value| -> Result<Evaluation, String> {
        let (result, intermediates) = split_intermediates(v);
        let intermediates = intermediates.as_object().cloned().unwrap_or_default();
        Ok((None, result, intermediates))
    };
    let mut intermediates = Map::new();
    let circuit = match method.id {
        "divider.equal-wilkinson" => {
            return sample(samples::equal_wilkinson(&WilkinsonInput {
                design_frequency_hz: f(inputs, "designFrequencyHz"),
                f_hz: f(inputs, "fHz"),
                z0_ohm: f(inputs, "z0Ohm"),
                reference_planes: s(inputs, "referencePlanes"),
            })?);
        }
        "active.power-accounting" => {
            return sample(samples::active_power_accounting(&PowerInput {
                f_hz: f(inputs, "fHz"),
                pin_w: f(inputs, "pinW"),
                pout_w: f(inputs, "poutW"),
                pdc_w: f(inputs, "pdcW"),
                power_convention: s(inputs, "powerConvention"),
                energy_boundary: s(inputs, "energyBoundary"),
            })?);
        }
        "matching.single-shunt-stub" => {
            return sample(samples::single_shunt_stub(&StubInput {
                f_hz: f(inputs, "fHz"),
                z0_ohm: f(inputs, "z0Ohm"),
                load_re_ohm: f(inputs, "loadReOhm"),
                load_im_ohm: f(inputs, "loadImOhm"),
                termination: s(inputs, "termination"),
            })?);
        }
        "phase.two-state-sample" => {
            return sample(samples::phase_state_sample(&PhaseInput {
                f_hz: f(inputs, "fHz"),
                z0_ohm: f(inputs, "z0Ohm"),
                h0: (f(inputs, "h0Re"), f(inputs, "h0Im")),
                h1: (f(inputs, "h1Re"), f(inputs, "h1Im")),
                reference_planes: s(inputs, "referencePlanes"),
            })?);
        }
        "active.two-port-sample" => {
            let pair = |k: &str| (f(inputs, &format!("{k}Re")), f(inputs, &format!("{k}Im")));
            return sample(samples::two_port_sample(&TwoPortInput {
                f_hz: f(inputs, "fHz"),
                z0_ohm: f(inputs, "z0Ohm"),
                values: ["s11", "s21", "s12", "s22", "gammaSource", "gammaLoad"].map(pair),
            })?);
        }
        "matching.pi-t-reactive" => {
            let c = engine::reactive_pi_t(
                s(inputs, "topology"),
                f(inputs, "sourceR"),
                f(inputs, "loadR"),
                f(inputs, "fHz"),
                f(inputs, "virtualRatio"),
            )?;
            if let Some(synthesis) = c.head.get("synthesis") {
                intermediates.insert("synthesis".into(), synthesis.clone());
            }
            c
        }
        "attenuator.matched-resistive" => {
            let a = f(inputs, "attenuationDb");
            let c = engine::attenuator(s(inputs, "topology"), a, f(inputs, "rOhm"), f(inputs, "fHz"))?;
            intermediates.insert("nominal_voltage_ratio".into(), num(10f64.powf(a / 20.0)));
            intermediates.insert("nominal_matched_power_fraction".into(), num(10f64.powf(-a / 10.0)));
            intermediates.insert("attenuation_nepers".into(), num(a * LN_10 / 20.0));
            c
        }
        "filter.ladder" => engine::filter(&FilterSpec {
            family: s(inputs, "family"),
            kind: s(inputs, "type"),
            order: f(inputs, "order"),
            r_ohm: f(inputs, "rOhm"),
            f1_hz: f(inputs, "f1Hz"),
            f2_hz: f(inputs, "f2Hz"),
            ripple_db: f(inputs, "rippleDb"),
            q: inputs.get("q").and_then(Value::as_f64),
        })?,
        "filter.lowpass-mask" => {
            let selection = engine::order_for_mask(
                s(inputs, "family"),
                f(inputs, "fpHz"),
                f(inputs, "fsHz"),
                f(inputs, "apDb"),
                f(inputs, "asDb"),
            )?;
            if !selection.supported {
                return Err(format!(
                    "Mask requires order {}; implemented range is 1–9",
                    js_integer_text(selection.order)
                ));
            }
            let c = engine::filter(&FilterSpec {
                family: s(inputs, "family"),
                kind: "lp",
                order: selection.order,
                r_ohm: f(inputs, "rOhm"),
                f1_hz: selection.f1_hz,
                f2_hz: selection.f1_hz,
                ripple_db: selection.ripple_db,
                q: inputs.get("q").and_then(Value::as_f64),
            })?;
            intermediates.insert("order_selection".into(), selection.value());
            c
        }
        "matching.l-network" => {
            engine::matching(f(inputs, "sourceR"), f(inputs, "loadR"), f(inputs, "fHz"), s(inputs, "kind"))?.0
        }
        "line.lossless" => {
            let result = samples::line(&LineInput {
                z0: f(inputs, "z0"),
                load_re: f(inputs, "loadRe"),
                load_im: f(inputs, "loadIm"),
                length_m: f(inputs, "lengthM"),
                epsilon_eff: f(inputs, "epsilonEff"),
                f_hz: f(inputs, "fHz"),
                source_r: f(inputs, "sourceR"),
            })?;
            let phase_deg = result.get("phaseDeg").and_then(Value::as_f64).unwrap_or(f64::NAN);
            intermediates.insert("angular_frequency_rad_s".into(), num(2.0 * PI * f(inputs, "fHz")));
            intermediates.insert("phase_rad".into(), num(phase_deg * PI / 180.0));
            return Ok((None, result, intermediates));
        }
        "resonator.lc" => {
            let (l, c) = (f(inputs, "inductanceH"), f(inputs, "capacitanceF"));
            let (f0, result) = samples::resonator(l, c)?;
            intermediates.insert("lc_product_s2".into(), num(l * c));
            intermediates.insert("angular_frequency_rad_s".into(), num(2.0 * PI * f0));
            return Ok((None, result, intermediates));
        }
        _ => return Err("Unknown registered method".into()),
    };
    Ok((Some(circuit), Value::Null, intermediates))
}
/// Full original request `{method_id, method_version, inputs, component_values}`.
pub fn invoke(request: &Value) -> Result<Value, String> {
    let r = exact_keys(request, &["method_id", "method_version", "inputs", "component_values"], "method request")?;
    let method = r
        .get("method_id")
        .and_then(Value::as_str)
        .and_then(find)
        .ok_or("Unknown registered method")?;
    if r.get("method_version").and_then(Value::as_str) != Some(method.version) {
        return Err("Unsupported method version".into());
    }
    let inputs = normalized_inputs(method, r.get("inputs").unwrap_or(&Value::Null))?;
    let (mut circuit, mut result, mut intermediates) = evaluate(method, &inputs)?;
    let empty = Value::Object(Map::new());
    let values = match r.get("component_values") {
        None | Some(Value::Null) => &empty,
        Some(v) => v,
    };
    let values = object(values, "component_values")?;
    for (id, v) in values {
        let part = circuit
            .as_mut()
            .and_then(|c| c.parts.iter_mut().find(|p| &p.id == id))
            .ok_or_else(|| format!("Unknown circuit component {id}"))?;
        match v.as_f64() {
            // Parts and sections share actual objects in the generator; do not retain a separate curve-only edit.
            Some(x) if x.is_finite() && x > 0.0 => part.value = x,
            _ => return Err(format!("{id} must be positive and finite in {}", part.kind.unit())),
        }
    }
    if let Some(c) = &circuit {
        let mut r = Map::new();
        r.insert("reference_response".into(), engine::response(c, c.f_ref)?.value());
        if method.id == "filter.lowpass-mask" {
            let mask = engine::lowpass_mask(c, f(&inputs, "fpHz"), f(&inputs, "fsHz"), f(&inputs, "apDb"), f(&inputs, "asDb"))?;
            r.insert("mask".into(), mask);
        }
        result = Value::Object(r);
        intermediates = circuit_intermediates(c, intermediates);
    }
    let evidence = circuit
        .as_ref()
        .and_then(|c| c.evidence_class().map(str::to_owned))
        .or_else(|| result.get("scope").and_then(Value::as_str).map(str::to_owned))
        .unwrap_or_else(|| "IDEAL_CIRCUIT_ANALYSIS".into());
    let calculation = obj([
        ("schema", "metahz.learning-calculation/1".into()),
        ("method_id", method.id.into()),
        ("method_version", method.version.into()),
        ("inputs", Value::Object(inputs)),
        ("component_values", Value::Object(values.clone())),
        ("intermediates", Value::Object(intermediates)),
        ("circuit", circuit.take().map_or(Value::Null, |c| c.value())),
        ("result", result),
        ("evidence_class", evidence.into()),
        ("physical_qualified", false.into()),
        ("limitations", strs(&method.domain)),
    ]);
    if !finite_tree(&calculation) {
        return Err("Calculation overflow: use a finite supported domain".into());
    }
    Ok(calculation)
}
/// Regenerates the circuit of a calculation, as `evaluate` + component edits, for sweeps.
pub fn circuit_of(calculation: &Value) -> Result<Option<Circuit>, String> {
    let method = calculation
        .get("method_id")
        .and_then(Value::as_str)
        .and_then(find)
        .ok_or("Unknown registered method")?;
    let inputs = normalized_inputs(method, calculation.get("inputs").unwrap_or(&Value::Null))?;
    let (circuit, _, _) = evaluate(method, &inputs)?;
    let Some(mut c) = circuit else { return Ok(None) };
    if let Some(values) = calculation.get("component_values").and_then(Value::as_object) {
        for (id, v) in values {
            let part = c.parts.iter_mut().find(|p| &p.id == id).ok_or_else(|| format!("Unknown circuit component {id}"))?;
            part.value = v.as_f64().filter(|x| x.is_finite() && *x > 0.0).ok_or_else(|| format!("{id} must be positive and finite in {}", part.kind.unit()))?;
        }
    }
    Ok(Some(c))
}
/// `physicalSeed`: unbound component targets for an implemented RLC circuit.
pub fn physical_seed(calculation: &Value) -> Result<Value, String> {
    let invocation = invocation_of(calculation);
    let current = invoke(&invocation)?;
    if current["circuit"].is_null() || current["method_id"] == "matching.pi-t-reactive" {
        return Err("This method has no implemented physical circuit seed".into());
    }
    let targets = current["circuit"]["parts"]
        .as_array()
        .map(|parts| {
            parts
                .iter()
                .map(|p| {
                    let unit = match p["kind"].as_str() {
                        Some("C") => Kind::C.unit(),
                        Some("L") => Kind::L.unit(),
                        _ => Kind::R.unit(),
                    };
                    obj([
                        ("component_id", p["id"].clone()),
                        ("kind", p["kind"].clone()),
                        ("requested_value", p["value"].clone()),
                        ("unit", unit.into()),
                    ])
                })
                .collect()
        })
        .unwrap_or_default();
    Ok(obj([
        ("schema", "metahz.learning-physical-seed/1".into()),
        ("method_id", current["method_id"].clone()),
        ("method_version", current["method_version"].clone()),
        ("invocation", invocation_of(&current)),
        ("circuit", current["circuit"].clone()),
        ("targets", Value::Array(targets)),
        ("process_binding", Value::Null),
        ("physical_status", "BLOCKED_MISSING_PROCESS_BINDING".into()),
        ("physical_qualified", false.into()),
    ]))
}
/// `invocationOf`.
pub fn invocation_of(calculation: &Value) -> Value {
    obj([
        ("method_id", calculation["method_id"].clone()),
        ("method_version", calculation["method_version"].clone()),
        ("inputs", calculation["inputs"].clone()),
        ("component_values", calculation["component_values"].clone()),
    ])
}
