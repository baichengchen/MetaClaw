//! Ladder, matching and attenuator circuits plus their power-wave response.
//! Ported operation-for-operation from `shared/rf-learning/rf-engine.mjs` 6.0.0.
use super::complex::{C, ONE, ZERO, abs, add, div, inv, js_max, js_min, mul, scale, sub, value, z};
use super::json::{nums, obj, opt, strs, num};
use serde_json::{Map, Value};
use std::f64::consts::{LN_10, PI};

pub const VERSION: &str = "6.0.0";
pub const FAMILIES: &[&str] = &["butterworth", "chebyshev1"];

pub fn finite(v: f64, name: &str) -> Result<f64, String> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(format!("{name} must be a finite number"))
    }
}
pub fn positive(v: f64, name: &str) -> Result<f64, String> {
    finite(v, name)?;
    if v <= 0.0 {
        return Err(format!("{name} must be positive"));
    }
    Ok(v)
}
fn integer(v: f64, lo: usize, hi: usize, name: &str) -> Result<usize, String> {
    finite(v, name)?;
    if v.fract() != 0.0 || v < lo as f64 || v > hi as f64 {
        return Err(format!("{name} must be an integer {lo}–{hi}"));
    }
    Ok(v as usize)
}
pub fn choose<'a>(v: &'a str, vals: &[&str], name: &str) -> Result<&'a str, String> {
    if vals.contains(&v) {
        Ok(v)
    } else {
        Err(format!("Unsupported {name}"))
    }
}
fn db(a: f64) -> Option<f64> {
    if a == 0.0 { None } else { Some(20.0 * a.log10()) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    R,
    L,
    C,
}
impl Kind {
    pub fn tag(self) -> &'static str {
        match self {
            Kind::R => "R",
            Kind::L => "L",
            Kind::C => "C",
        }
    }
    /// SI kernel unit used by component edits and physical seeds.
    pub fn unit(self) -> &'static str {
        match self {
            Kind::R => "ohm",
            Kind::L => "H",
            Kind::C => "F",
        }
    }
}
#[derive(Clone, Debug)]
pub struct Part {
    pub id: String,
    pub kind: Kind,
    pub value: f64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    Series,
    Shunt,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Topology {
    Single,
    Series,
    Parallel,
}
impl Placement {
    pub fn tag(self) -> &'static str {
        match self {
            Placement::Series => "series",
            Placement::Shunt => "shunt",
        }
    }
}
impl Topology {
    pub fn tag(self) -> &'static str {
        match self {
            Topology::Single => "single",
            Topology::Series => "series",
            Topology::Parallel => "parallel",
        }
    }
}
/// Sections index into `parts`, so one edit changes both views as the
/// original shared objects do. `parts` keeps the original order, which for
/// the L match differs from section order.
#[derive(Clone, Debug)]
pub struct Section {
    pub id: String,
    pub placement: Placement,
    pub topology: Topology,
    pub parts: Vec<usize>,
}
#[derive(Clone, Debug)]
pub struct Circuit {
    /// Kind-specific original fields (kind, version, spec, prototype, q, synthesis, …).
    pub head: Map<String, Value>,
    pub parts: Vec<Part>,
    pub sections: Vec<Section>,
    pub rs: f64,
    pub rl: f64,
    pub f_ref: f64,
    /// `spec.q`: constant-ESR Q or ideal.
    pub q: Option<f64>,
}
fn part_value(p: &Part) -> Value {
    obj([
        ("id", p.id.as_str().into()),
        ("kind", p.kind.tag().into()),
        ("value", num(p.value)),
    ])
}
impl Circuit {
    pub fn value(&self) -> Value {
        let mut m = self.head.clone();
        m.insert(
            "sections".into(),
            Value::Array(
                self.sections
                    .iter()
                    .map(|s| {
                        obj([
                            ("id", s.id.as_str().into()),
                            ("placement", s.placement.tag().into()),
                            ("topology", s.topology.tag().into()),
                            (
                                "parts",
                                Value::Array(s.parts.iter().map(|&i| part_value(&self.parts[i])).collect()),
                            ),
                        ])
                    })
                    .collect(),
            ),
        );
        m.insert("parts".into(), Value::Array(self.parts.iter().map(part_value).collect()));
        m.insert("rs".into(), num(self.rs));
        m.insert("rl".into(), num(self.rl));
        m.insert("fRefHz".into(), num(self.f_ref));
        Value::Object(m)
    }
    pub fn evidence_class(&self) -> Option<&str> {
        self.head.get("evidenceClass").and_then(Value::as_str)
    }
}
fn head<const N: usize>(pairs: [(&str, Value); N]) -> Map<String, Value> {
    match obj(pairs) {
        Value::Object(m) => m,
        _ => Map::new(),
    }
}

pub struct Prototype {
    pub g: Vec<f64>,
    pub load_ratio: f64,
    /// Chebyshev ε, η, γ.
    pub chebyshev: Option<(f64, f64, f64)>,
}
impl Prototype {
    pub fn value(&self) -> Value {
        let mut m = head([("g", nums(&self.g)), ("loadRatio", num(self.load_ratio))]);
        if let Some((e, eta, gamma)) = self.chebyshev {
            m.insert("epsilon".into(), num(e));
            m.insert("eta".into(), num(eta));
            m.insert("gamma".into(), num(gamma));
        }
        Value::Object(m)
    }
}
pub fn prototype(family: &str, n: f64, ripple_db: f64) -> Result<Prototype, String> {
    choose(family, FAMILIES, "prototype")?;
    let n = integer(n, 1, 9, "order")?;
    if family == "butterworth" {
        let g = (0..n)
            .map(|k| 2.0 * (((2 * k + 1) as f64) * PI / ((2 * n) as f64)).sin())
            .collect();
        return Ok(Prototype { g, load_ratio: 1.0, chebyshev: None });
    }
    positive(ripple_db, "ripple")?;
    if ripple_db > 6.0 {
        return Err("Lesson ripple domain is (0,6] dB".into());
    }
    let eps = (ripple_db * LN_10 / 10.0).exp_m1().sqrt();
    let eta = (1.0 / eps).asinh();
    let gamma = (eta / n as f64).sinh();
    let mut g: Vec<f64> = Vec::with_capacity(n);
    for k in 1..=n {
        let a = (((2 * k - 1) as f64) * PI / ((2 * n) as f64)).sin();
        let v = if k == 1 {
            2.0 * a / gamma
        } else {
            let s = (((k - 1) as f64) * PI / n as f64).sin();
            4.0 * (((2 * k - 3) as f64) * PI / ((2 * n) as f64)).sin() * a / ((gamma * gamma + s * s) * g[k - 2])
        };
        g.push(v);
    }
    let t = (eta / 2.0).tanh();
    // Series-first ladder: even order has unequal real load termination.
    let load_ratio = if n % 2 == 1 { 1.0 } else { 1.0 / (t * t) };
    Ok(Prototype { g, load_ratio, chebyshev: Some((eps, eta, gamma)) })
}

pub struct FilterSpec<'a> {
    pub family: &'a str,
    pub kind: &'a str,
    pub order: f64,
    pub r_ohm: f64,
    pub f1_hz: f64,
    pub f2_hz: f64,
    pub ripple_db: f64,
    pub q: Option<f64>,
}
fn push_part(parts: &mut Vec<Part>, kind: Kind, value: f64) -> Result<usize, String> {
    positive(value, "component value")?;
    let count = parts.iter().filter(|p| p.kind == kind).count();
    parts.push(Part { id: format!("{}{}", kind.tag(), count + 1), kind, value });
    Ok(parts.len() - 1)
}
pub fn filter(spec: &FilterSpec) -> Result<Circuit, String> {
    let family = choose(spec.family, FAMILIES, "family")?;
    let ty = choose(spec.kind, &["lp", "hp", "bp", "bs"], "filter type")?;
    let n = integer(spec.order, 1, 9, "order")?;
    let r = positive(spec.r_ohm, "source resistance")?;
    let f1 = positive(spec.f1_hz, "frequency")?;
    let band = ty == "bp" || ty == "bs";
    let f2 = if band { positive(spec.f2_hz, "upper frequency")? } else { f1 };
    if band && f2 <= f1 {
        return Err("Upper edge must exceed lower edge".into());
    }
    let p = prototype(family, n as f64, spec.ripple_db)?;
    let (w1, w2) = (2.0 * PI * f1, 2.0 * PI * f2);
    let (w0, bw) = ((w1 * w2).sqrt(), w2 - w1);
    let q = match spec.q {
        None => None,
        Some(q) => Some(positive(q, "Q")?),
    };
    if q.is_some_and(|q| q < 1.0) {
        return Err("Fixed-Q lesson requires Q >= 1".into());
    }
    let (mut parts, mut sections) = (Vec::new(), Vec::new());
    for (k, &g) in p.g.iter().enumerate() {
        let series = k % 2 == 0;
        let ps = &mut parts;
        let (topology, members) = match (ty, series) {
            ("lp", true) => (Topology::Single, vec![push_part(ps, Kind::L, r * g / w1)?]),
            ("lp", false) => (Topology::Single, vec![push_part(ps, Kind::C, g / (r * w1))?]),
            ("hp", true) => (Topology::Single, vec![push_part(ps, Kind::C, 1.0 / (r * g * w1))?]),
            ("hp", false) => (Topology::Single, vec![push_part(ps, Kind::L, r / (g * w1))?]),
            ("bp", true) => {
                let l = push_part(ps, Kind::L, r * g / bw)?;
                (Topology::Series, vec![l, push_part(ps, Kind::C, bw / (r * g * w0 * w0))?])
            }
            ("bp", false) => {
                let l = push_part(ps, Kind::L, r * bw / (g * w0 * w0))?;
                (Topology::Parallel, vec![l, push_part(ps, Kind::C, g / (r * bw))?])
            }
            (_, true) => {
                let l = push_part(ps, Kind::L, r * g * bw / (w0 * w0))?;
                (Topology::Parallel, vec![l, push_part(ps, Kind::C, 1.0 / (r * g * bw))?])
            }
            (_, false) => {
                let l = push_part(ps, Kind::L, r / (g * bw))?;
                (Topology::Series, vec![l, push_part(ps, Kind::C, g * bw / (r * w0 * w0))?])
            }
        };
        sections.push(Section {
            id: format!("S{}", k + 1),
            placement: if series { Placement::Series } else { Placement::Shunt },
            topology,
            parts: members,
        });
    }
    let spec_value = obj([
        ("family", family.into()),
        ("type", ty.into()),
        ("order", num(n as f64)),
        ("rOhm", num(r)),
        ("f1Hz", num(f1)),
        ("f2Hz", num(f2)),
        ("rippleDb", num(spec.ripple_db)),
        ("q", opt(q)),
    ]);
    Ok(Circuit {
        head: head([
            ("kind", "ladder_filter".into()),
            ("version", VERSION.into()),
            ("spec", spec_value),
            ("prototype", p.value()),
            ("physical_success", false.into()),
            (
                "evidenceClass",
                if q.is_none() { "IDEAL_LUMPED_ANALYSIS" } else { "FIXED_ESR_LESSON_ANALYSIS" }.into(),
            ),
            (
                "limitations",
                strs(&[
                    "No process or geometry binding",
                    "No native extraction or physical qualification",
                    "Q loss is constant ESR at the reference frequency, not a broadband device model",
                ]),
            ),
        ]),
        parts,
        sections,
        rs: r,
        rl: r * p.load_ratio,
        f_ref: w0 / (2.0 * PI),
        q,
    })
}

fn impedance(p: &Part, f_hz: f64, q: Option<f64>, f_ref: f64) -> Result<C, String> {
    let w = 2.0 * PI * positive(f_hz, "evaluation frequency")?;
    if p.kind == Kind::R {
        return Ok(z(positive(p.value, "resistance")?, 0.0));
    }
    let wr = 2.0 * PI * f_ref;
    let loss = match q {
        None => 0.0,
        Some(q) if p.kind == Kind::L => wr * p.value / q,
        Some(q) => 1.0 / (wr * p.value * q),
    };
    Ok(z(loss, if p.kind == Kind::L { w * p.value } else { -1.0 / (w * p.value) }))
}
enum SectionValue {
    Open,
    Short,
    Z(C),
}
fn close_to_zero(t: C, items: &[C]) -> bool {
    abs(t) <= 32.0 * f64::EPSILON * items.iter().fold(1e-300, |m, x| js_max(m, abs(*x)))
}
fn section_value(c: &Circuit, s: &Section, f: f64) -> Result<SectionValue, String> {
    let a = s
        .parts
        .iter()
        .map(|&i| impedance(&c.parts[i], f, c.q, c.f_ref))
        .collect::<Result<Vec<_>, _>>()?;
    let zi = match s.topology {
        Topology::Single => a[0],
        Topology::Series => a.iter().fold(ZERO, |t, x| add(t, *x)),
        Topology::Parallel => {
            let ys = a.iter().map(|x| inv(*x)).collect::<Result<Vec<_>, _>>()?;
            let y = ys.iter().fold(ZERO, |t, x| add(t, *x));
            if c.q.is_none() && close_to_zero(y, &ys) {
                return Ok(SectionValue::Open);
            }
            inv(y)?
        }
    };
    if c.q.is_none() && close_to_zero(zi, &a) {
        return Ok(SectionValue::Short);
    }
    Ok(SectionValue::Z(zi))
}
type Abcd = [C; 4];
fn mm(a: Abcd, b: Abcd) -> Abcd {
    [
        add(mul(a[0], b[0]), mul(a[1], b[2])),
        add(mul(a[0], b[1]), mul(a[1], b[3])),
        add(mul(a[2], b[0]), mul(a[3], b[2])),
        add(mul(a[2], b[1]), mul(a[3], b[3])),
    ]
}
#[derive(Clone, Debug)]
pub struct Response {
    pub s21: C,
    pub s11: C,
    pub transmission_db: Option<f64>,
    pub reflection_db: Option<f64>,
    pub phase_rad: Option<f64>,
    pub accepted_fraction: f64,
    pub transmitted_fraction: f64,
    pub loss_fraction: f64,
    pub analytic_limit: bool,
}
impl Response {
    pub fn value(&self) -> Value {
        let mut m = head([
            ("s21", value(self.s21)),
            ("s11", value(self.s11)),
            ("transmissionDb", opt(self.transmission_db)),
            ("reflectionDb", opt(self.reflection_db)),
            ("phaseRad", opt(self.phase_rad)),
            ("acceptedFraction", num(self.accepted_fraction)),
            ("transmittedFraction", num(self.transmitted_fraction)),
            ("lossFraction", num(self.loss_fraction)),
        ]);
        if self.analytic_limit {
            m.insert("analyticLimit".into(), true.into());
        }
        Value::Object(m)
    }
}
pub fn from_abcd(m: Abcd, rs: f64, rl: f64) -> Result<Response, String> {
    let left = add(scale(m[0], rl), m[1]);
    let right = add(scale(m[2], rs * rl), scale(m[3], rs));
    let den = add(left, right);
    let s21 = div(z(2.0 * (rs * rl).sqrt(), 0.0), den)?;
    let s11 = div(sub(left, right), den)?;
    let (a21, a11) = (abs(s21), abs(s11));
    let r = Response {
        s21,
        s11,
        transmission_db: db(a21),
        reflection_db: db(a11),
        phase_rad: Some(s21.im.atan2(s21.re)),
        accepted_fraction: 1.0 - a11 * a11,
        transmitted_fraction: a21 * a21,
        loss_fraction: 1.0 - a11 * a11 - a21 * a21,
        analytic_limit: false,
    };
    for v in [s21.re, s21.im, s11.re, s11.im, r.loss_fraction] {
        finite(v, "network response")?;
    }
    Ok(r)
}
pub fn response(c: &Circuit, f_hz: f64) -> Result<Response, String> {
    positive(f_hz, "frequency")?;
    let mut m: Abcd = [ONE, ZERO, ZERO, ONE];
    for s in &c.sections {
        let v = section_value(c, s, f_hz)?;
        let series = s.placement == Placement::Series;
        let a = match (series, v) {
            // At a lossless ideal open series or short shunt, use the exact limiting reflection through the upstream network.
            (true, SectionValue::Open) | (false, SectionValue::Short) => {
                let (n, d) = if series {
                    (m[0], m[2])
                } else {
                    (add(mul(m[0], ZERO), m[1]), add(mul(m[2], ZERO), m[3]))
                };
                let s11 = div(sub(n, scale(d, c.rs)), add(n, scale(d, c.rs)))?;
                let a = abs(s11);
                return Ok(Response {
                    s21: ZERO,
                    s11,
                    transmission_db: None,
                    reflection_db: db(a),
                    phase_rad: None,
                    accepted_fraction: 1.0 - a * a,
                    transmitted_fraction: 0.0,
                    loss_fraction: 1.0 - a * a,
                    analytic_limit: true,
                });
            }
            (_, SectionValue::Open | SectionValue::Short) => continue,
            (_, SectionValue::Z(a)) => a,
        };
        m = mm(m, if series { [ONE, a, ZERO, ONE] } else { [ONE, ZERO, inv(a)?, ONE] });
    }
    from_abcd(m, c.rs, c.rl)
}
/// Logarithmic sweep with the original sample spacing and limits.
pub fn sweep(c: &Circuit, lo: f64, hi: f64, count: f64) -> Result<Vec<(f64, Response)>, String> {
    positive(lo, "sweep low")?;
    positive(hi, "sweep high")?;
    if hi <= lo {
        return Err("Sweep limits".into());
    }
    let count = integer(count, 2, 4001, "samples")?;
    (0..count)
        .map(|i| {
            let f = lo * (hi / lo).powf(i as f64 / (count - 1) as f64);
            response(c, f).map(|r| (f, r))
        })
        .collect()
}

pub struct MaskSelection {
    pub order: f64,
    pub f1_hz: f64,
    pub ripple_db: f64,
    pub supported: bool,
}
impl MaskSelection {
    pub fn value(&self) -> Value {
        obj([
            ("order", num(self.order)),
            ("f1Hz", num(self.f1_hz)),
            ("rippleDb", num(self.ripple_db)),
            ("supported", self.supported.into()),
            ("scope", "IDEAL_LOW_PASS_MASK".into()),
        ])
    }
}
pub fn order_for_mask(family: &str, fp: f64, fs: f64, ap: f64, as_: f64) -> Result<MaskSelection, String> {
    choose(family, FAMILIES, "family")?;
    positive(fp, "pass edge")?;
    positive(fs, "stop edge")?;
    positive(ap, "pass attenuation")?;
    positive(as_, "stop attenuation")?;
    if fs <= fp || as_ <= ap {
        return Err("Low-pass mask requires fs > fp and As > Ap".into());
    }
    let ratio = (as_ * LN_10 / 10.0).exp_m1() / (ap * LN_10 / 10.0).exp_m1();
    let wr = fs / fp;
    let butterworth = family == "butterworth";
    let n = if butterworth {
        ratio.ln() / (2.0 * wr.ln())
    } else {
        ratio.sqrt().acosh() / wr.acosh()
    }
    .ceil();
    let fc = if butterworth {
        fp / (ap * LN_10 / 10.0).exp_m1().powf(1.0 / (2.0 * n))
    } else {
        fp
    };
    Ok(MaskSelection { order: n, f1_hz: fc, ripple_db: ap, supported: (1.0..=9.0).contains(&n) })
}
pub fn lowpass_mask(c: &Circuit, fp: f64, fs: f64, ap: f64, as_: f64) -> Result<Value, String> {
    positive(fp, "fp")?;
    positive(fs, "fs")?;
    positive(ap, "Ap")?;
    positive(as_, "As")?;
    if fs <= fp || as_ <= ap {
        return Err("Mask ordering".into());
    }
    let (a, b) = (response(c, fp)?, response(c, fs)?);
    let tol = 1e-9;
    let pass = a.transmission_db.is_some_and(|t| t >= -ap - tol);
    let stop = b.transmission_db.is_none_or(|t| t <= -as_ + tol);
    Ok(obj([
        (
            "verdict",
            if pass && stop { "PASS_AT_TWO_CHECK_POINTS" } else { "FAIL_AT_CHECK_POINT" }.into(),
        ),
        ("comparisonToleranceDb", num(tol)),
        ("passEdgeDb", opt(a.transmission_db)),
        ("stopEdgeDb", opt(b.transmission_db)),
        ("passEdge", pass.into()),
        ("stopEdge", stop.into()),
        ("scope", "TWO_FREQUENCY_LESSON_CHECK_NOT_CONTINUOUS_BAND".into()),
        ("physical_success", false.into()),
    ]))
}

/// Real-resistance L match; also returns the transformation Q.
pub fn matching(rs: f64, rl: f64, f_hz: f64, kind: &str) -> Result<(Circuit, f64), String> {
    positive(rs, "source")?;
    positive(rl, "load")?;
    positive(f_hz, "frequency")?;
    choose(kind, &["lowpass", "highpass"], "matching family")?;
    let q = (js_max(rs, rl) / js_min(rs, rl) - 1.0).sqrt();
    let w = 2.0 * PI * f_hz;
    let sgn = if kind == "lowpass" { 1.0 } else { -1.0 };
    let mut h = head([
        ("kind", "l_match".into()),
        ("spec", obj([("q", Value::Null)])),
        ("q", num(q)),
        ("physical_success", false.into()),
    ]);
    if q < 1e-14 {
        let c = Circuit { head: h, parts: vec![], sections: vec![], rs, rl, f_ref: f_hz, q: None };
        return Ok((c, q));
    }
    h.insert("evidenceClass".into(), "IDEAL_RESISTIVE_L_MATCH".into());
    let xs = sgn * q * js_min(rs, rl);
    let bp = sgn * q / js_max(rs, rl);
    let ps = if xs > 0.0 {
        Part { id: "L1".into(), kind: Kind::L, value: xs / w }
    } else {
        Part { id: "C1".into(), kind: Kind::C, value: -1.0 / (w * xs) }
    };
    let pp = if bp > 0.0 {
        Part { id: "C1".into(), kind: Kind::C, value: bp / w }
    } else {
        Part { id: "L1".into(), kind: Kind::L, value: -1.0 / (w * bp) }
    };
    let s = Section { id: "series".into(), placement: Placement::Series, topology: Topology::Single, parts: vec![0] };
    let p = Section { id: "shunt".into(), placement: Placement::Shunt, topology: Topology::Single, parts: vec![1] };
    let sections = if rl > rs { vec![s, p] } else { vec![p, s] };
    Ok((Circuit { head: h, parts: vec![ps, pp], sections, rs, rl, f_ref: f_hz, q: None }, q))
}
pub const REACTIVE_VERSION: &str = "6.2.0";
pub fn reactive_pi_t(topology: &str, source_r: f64, load_r: f64, f_hz: f64, virtual_ratio: f64) -> Result<Circuit, String> {
    choose(topology, &["pi", "t"], "reactive matching topology")?;
    positive(source_r, "source resistance")?;
    positive(load_r, "load resistance")?;
    positive(f_hz, "frequency")?;
    finite(virtual_ratio, "virtual resistance ratio")?;
    if virtual_ratio <= 1.0 {
        return Err("Virtual resistance ratio must be strictly greater than 1; the degenerate boundary belongs to the L-network method".into());
    }
    let pi = topology == "pi";
    let (lo, hi) = (js_min(source_r, load_r), js_max(source_r, load_r));
    let rv = if pi { lo / virtual_ratio } else { hi * virtual_ratio };
    positive(rv, "virtual resistance")?;
    let outside = if pi { rv >= lo } else { rv <= hi };
    if outside {
        return Err("Virtual resistance is outside the strict topology domain".into());
    }
    // Two existing real-termination L matches, joined at their virtual plane.
    // Rv is not an inserted resistor. Adjacent series L (pi) or shunt C (T)
    // combine by addition; source/load reversal retains the physical order.
    let (left, source_q) = matching(source_r, rv, f_hz, "lowpass")?;
    let (right, load_q) = matching(rv, load_r, f_hz, "lowpass")?;
    let sequence: Vec<f64> = [&left, &right]
        .iter()
        .flat_map(|c| c.sections.iter().map(move |s| c.parts[s.parts[0]].value))
        .collect();
    if sequence.len() != 4 {
        return Err("Degenerate L section is not supported in this three-element branch".into());
    }
    let ids = if pi { ["C1", "L1", "C2"] } else { ["L1", "C1", "L2"] };
    let values = [sequence[0], sequence[1] + sequence[2], sequence[3]];
    let placements = if pi {
        [Placement::Shunt, Placement::Series, Placement::Shunt]
    } else {
        [Placement::Series, Placement::Shunt, Placement::Series]
    };
    let mut parts = Vec::new();
    for (id, v) in ids.iter().zip(values) {
        let kind = if id.starts_with('C') { Kind::C } else { Kind::L };
        parts.push(Part { id: (*id).into(), kind, value: positive(v, &format!("{id} SI value"))? });
    }
    let sections = (0..3)
        .map(|i| Section {
            id: format!("{topology}_{}", i + 1),
            placement: placements[i],
            topology: Topology::Single,
            parts: vec![i],
        })
        .collect();
    let synthesis = obj([
        ("virtual_resistance_ohm", num(rv)),
        ("source_section_q", num(source_q)),
        ("load_section_q", num(load_q)),
        ("degree_of_freedom", "virtual resistance ratio; not overall loaded Q".into()),
        (
            "source_locator",
            "Supplied handbook06 L equations and SC29; two back-to-back L transformations".into(),
        ),
        ("physical_generator", "NOT_IMPLEMENTED".into()),
    ]);
    Ok(Circuit {
        head: head([
            ("kind", format!("reactive_{topology}_match").into()),
            ("version", REACTIVE_VERSION.into()),
            (
                "spec",
                obj([("q", Value::Null), ("topology", topology.into()), ("virtualRatio", num(virtual_ratio))]),
            ),
            ("synthesis", synthesis),
            ("physical_success", false.into()),
            ("evidenceClass", "IDEAL_REAL_TERMINATION_REACTIVE_PI_T_MATCH".into()),
        ]),
        parts,
        sections,
        rs: source_r,
        rl: load_r,
        f_ref: f_hz,
        q: None,
    })
}
pub fn attenuator(topology: &str, attenuation_db: f64, r_ohm: f64, f_hz: f64) -> Result<Circuit, String> {
    choose(topology, &["t", "pi"], "attenuator topology")?;
    positive(r_ohm, "equal port resistance")?;
    positive(f_hz, "reference frequency")?;
    finite(attenuation_db, "attenuation")?;
    if !(0.0..=120.0).contains(&attenuation_db) {
        return Err("Attenuator lesson domain is 0–120 dB".into());
    }
    let a = attenuation_db * LN_10 / 20.0;
    let (mut parts, mut sections) = (Vec::new(), Vec::new());
    // The zero-loss limit is an explicit through, not infinite/zero resistors.
    if attenuation_db > 0.0 {
        let values = if topology == "t" {
            [r_ohm * (a / 2.0).tanh(), r_ohm / a.sinh(), r_ohm * (a / 2.0).tanh()]
        } else {
            [r_ohm / (a / 2.0).tanh(), r_ohm * a.sinh(), r_ohm / (a / 2.0).tanh()]
        };
        for (index, v) in values.into_iter().enumerate() {
            positive(v, "synthesized resistance")?;
            parts.push(Part { id: format!("R{}", index + 1), kind: Kind::R, value: v });
            let series = if topology == "t" { index != 1 } else { index == 1 };
            sections.push(Section {
                id: format!("S{}", index + 1),
                placement: if series { Placement::Series } else { Placement::Shunt },
                topology: Topology::Single,
                parts: vec![index],
            });
        }
    }
    let spec = obj([
        ("topology", topology.into()),
        ("attenuationDb", num(attenuation_db)),
        ("rOhm", num(r_ohm)),
        ("fHz", num(f_hz)),
        ("q", Value::Null),
    ]);
    Ok(Circuit {
        head: head([
            ("kind", "matched_resistive_attenuator".into()),
            ("version", VERSION.into()),
            ("spec", spec),
            ("physical_success", false.into()),
            ("evidenceClass", "IDEAL_RESISTIVE_ATTENUATOR".into()),
            (
                "limitations",
                strs(&[
                    "Equal real port resistances; ideal frequency-independent resistors",
                    "No process, parasitic, noise, thermal or power-rating model",
                    "Edited resistor values are evaluated as the actual circuit and need not remain matched",
                ]),
            ),
        ]),
        parts,
        sections,
        rs: r_ohm,
        rl: r_ohm,
        f_ref: f_hz,
        q: None,
    })
}
