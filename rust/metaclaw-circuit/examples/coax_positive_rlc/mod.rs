//! Exact positive-RLC realization of the frozen eight-section planar source law.
//! This example is deliberately separate from model admission and native dispatch.
use metaclaw_circuit::{
    coupling::{CouplingResourceLimits, PassiveStateSpace, coax::PlanarCoaxReduction},
    hb::Fourier,
};
use num_complex::Complex64 as C;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeSet, error::Error, fs, io::Write, path::Path};

mod check;
mod reference;
#[cfg(test)]
mod tests;
mod transformer;
#[cfg(test)]
mod transformer_tests;
type Result<T> = std::result::Result<T, Box<dyn Error>>;
pub const FREQUENCIES: [f64; 8] = [1e8, 2e9, 4e9, 6e9, 8e9, 10e9, 12e9, 14e9];
const LIMITS: CouplingResourceLimits = CouplingResourceLimits {
    maximum_passive_states: 256,
    maximum_noise_channels: 256,
};
const MAX_FILE: u64 = 4 * 1024 * 1024;
const MAX_OUTPUT: usize = 16 * 1024 * 1024;
const SECTIONS: usize = 8;
const TERMS: usize = 24;
const STATES: usize = 207;
const K_RATIO: f64 = 1.380_622_6e-23 / 1.380_649e-23;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Representation {
    DirectRlc,
    GroundedTransformer,
}

fn physical_files(
    rlc: &Rlc,
    binding: &Value,
    representation: Representation,
) -> Result<Vec<(String, Vec<u8>)>> {
    let grounded = representation == Representation::GroundedTransformer;
    let ac = |text: String| {
        if grounded {
            transformer::ac_policy(text)
        } else {
            Ok(text)
        }
    };
    let mut files = vec![
        ("coupled-dc.cir".into(), rlc.dc_deck(binding)?.into_bytes()),
        (
            "em-rlc.inc".into(),
            if grounded {
                transformer::subcircuit(rlc)?
            } else {
                rlc.subcircuit()
            }
            .into_bytes(),
        ),
        ("passive-port1.cir".into(), ac(rlc.ac_deck(0))?.into_bytes()),
        ("passive-port2.cir".into(), ac(rlc.ac_deck(1))?.into_bytes()),
        (
            "coupled-noise.cir".into(),
            ac(rlc.noise_deck())?.into_bytes(),
        ),
    ];
    if grounded {
        files.push((
            "GROUNDED_TRANSFORMER_PROFILE.json".into(),
            serde_json::to_vec_pretty(&transformer::metadata())?,
        ));
        files.push((
            "GROUNDED_NATIVE_NAME_ROSTER.json".into(),
            serde_json::to_vec_pretty(&transformer::name_roster(rlc, binding)?)?,
        ));
    }
    Ok(files)
}
// Private retained scientific inputs, never synthesized or silently substituted.
const ORIGINAL_CARDS: &str = "J:/MetaClaw/Experiments/nonlinear-rf-closure-20261104/coupled-gc-native-20261105T123005.904676Z/cards";
const ORIGINAL_N8: &str = "J:/MetaClaw/Experiments/nonlinear-rf-closure-20261104/coupling/eight-section-model-validation-20261105T122439.017073Z/coax-planar-eight-sections-validation-01";

fn require(ok: bool, message: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(message.into()) }
}
fn positive(value: f64) -> Result<f64> {
    require(
        value.is_finite() && value > 0.,
        "positive finite R/L/C coefficient required",
    )?;
    Ok(value)
}
fn bounded_read(path: &Path) -> Result<Vec<u8>> {
    require(
        fs::metadata(path)?.len() <= MAX_FILE,
        "input exceeds 4MiB bound",
    )?;
    Ok(fs::read(path)?)
}
fn write_new(path: &Path, data: &[u8]) -> Result<()> {
    let mut file = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)?;
    file.write_all(data)?;
    Ok(())
}
fn retained_source(model: &[u8], composition: &[u8]) -> Result<()> {
    require(
        model == bounded_read(&Path::new(ORIGINAL_N8).join("model/model.json"))?
            && composition
                == bounded_read(&Path::new(ORIGINAL_N8).join("actual-hb02/result.json"))?,
        "exact retained n8 model/composition bytes required; no alternate producer or fitted circuit",
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
enum Kind {
    R,
    L,
    C,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Part {
    name: String,
    kind: Kind,
    positive: String,
    negative: String,
    value_si: f64,
    temperature_c: Option<f64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Probe {
    index: usize,
    /// I(device), oriented from the positive to negative element terminal; or V(node).
    expression: String,
    scale_sqrt_j_per_si: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Rlc {
    parts: Vec<Part>,
    states: Vec<Probe>,
    main_h: f64,
    cell_f: f64,
    bulk_ohms: [f64; 2],
    skin_ohms: Vec<f64>,
    skin_h: Vec<f64>,
    source_bulk_ohms: f64,
}
fn boundary(index: usize) -> String {
    match index {
        0 => "P1".into(),
        SECTIONS => "P2".into(),
        _ => format!("N{index:02}"),
    }
}
impl Rlc {
    fn from_reduction(source: &PlanarCoaxReduction) -> Result<Self> {
        require(
            source.schema == "metaclaw.uniform-coax-planar-completion/1"
                && !source.native_coefficients_fitted
                && source.controls.sections == SECTIONS
                && source.inner.terms.len() == 12
                && source.outer.terms.len() == 12
                && source.controls.plan_identity == "coax-planar-eight-sections-01"
                && source.controls.minimum_hz == 1e8
                && source.controls.maximum_hz == 14.01e9,
            "frozen n8 planar source identity/term count/band required",
        )?;
        source.geometry.validate()?;
        let dx = positive(source.geometry.length_m / SECTIONS as f64)?;
        let reference = source.geometry.response(0., 16)?;
        let main_h = positive(
            (reference.external_inductance_h_m
                + positive(source.inner.instantaneous_inductance_h_m)?
                + positive(source.outer.instantaneous_inductance_h_m)?)
                * dx,
        )?;
        let cell_f = positive(reference.capacitance_f_m * dx)?;
        let bulk_ohms = [
            positive(source.inner.dc_ohm_m * dx)?,
            positive(source.outer.dc_ohm_m * dx)?,
        ];
        let mut skin_ohms = Vec::new();
        let mut skin_h = Vec::new();
        for term in source.inner.terms.iter().chain(&source.outer.terms) {
            skin_ohms.push(positive(term.resistance_ohm_m * dx)?);
            skin_h.push(positive(
                skin_ohms.last().unwrap() / positive(term.pole_rad_s)?,
            )?);
        }
        let mut rlc = Self {
            parts: Vec::new(),
            states: Vec::new(),
            main_h,
            cell_f,
            bulk_ohms,
            skin_ohms,
            skin_h,
            source_bulk_ohms: positive((source.inner.dc_ohm_m + source.outer.dc_ohm_m) * dx)?,
        };
        for k in 0..SECTIONS {
            let mut left = boundary(k);
            for (label, r) in [("DI", bulk_ohms[0]), ("DO", bulk_ohms[1])] {
                let right = format!("K{k:02}{label}");
                rlc.part(format!("R{label}{k:02}"), Kind::R, &left, &right, r);
                left = right;
            }
            let right = format!("K{k:02}M");
            let name = format!("LMAIN{k:02}");
            rlc.part(name.clone(), Kind::L, &left, &right, main_h);
            rlc.states.push(Probe {
                index: 25 * k,
                expression: format!("I(XEM:{name})"),
                scale_sqrt_j_per_si: main_h.sqrt(),
            });
            left = right;
            for j in 0..TERMS {
                let right = if j + 1 == TERMS {
                    boundary(k + 1)
                } else {
                    format!("K{k:02}S{j:02}")
                };
                let suffix = format!("{}{:02}_{:02}", if j < 12 { "I" } else { "O" }, k, j % 12);
                rlc.part(
                    format!("RK{suffix}"),
                    Kind::R,
                    &left,
                    &right,
                    rlc.skin_ohms[j],
                );
                let name = format!("LK{suffix}");
                rlc.part(name.clone(), Kind::L, &left, &right, rlc.skin_h[j]);
                rlc.states.push(Probe {
                    index: 25 * k + 1 + j,
                    expression: format!("I(XEM:{name})"),
                    scale_sqrt_j_per_si: rlc.skin_h[j].sqrt(),
                });
                left = right;
            }
        }
        for i in 0..=SECTIONS {
            let cap = if i == 0 || i == SECTIONS {
                cell_f / 2.
            } else {
                cell_f
            };
            rlc.part(format!("CLINE{i:02}"), Kind::C, &boundary(i), "0", cap);
            if (1..SECTIONS).contains(&i) {
                rlc.states.push(Probe {
                    index: 200 + i - 1,
                    expression: format!("V(XEM:{})", boundary(i)),
                    scale_sqrt_j_per_si: cell_f.sqrt(),
                });
            }
        }
        rlc.validate_roster()?;
        rlc.verify_source(&source.model)?;
        source.model.validate_with_limits(&LIMITS)?;
        Ok(rlc)
    }
    fn part(&mut self, name: String, kind: Kind, p: &str, n: &str, value_si: f64) {
        self.parts.push(Part {
            name,
            kind,
            positive: p.into(),
            negative: n.into(),
            value_si,
            temperature_c: (kind == Kind::R).then_some(26.85),
        });
    }
    fn validate_roster(&self) -> Result<()> {
        let counts = [Kind::R, Kind::L, Kind::C]
            .map(|kind| self.parts.iter().filter(|p| p.kind == kind).count());
        require(
            counts == [208, 200, 9] && self.states.len() == STATES,
            "208R/200L/9C and 207 states required",
        )?;
        let mut names = BTreeSet::new();
        for p in &self.parts {
            positive(p.value_si)?;
            require(
                names.insert(&p.name)
                    && p.positive != p.negative
                    && p.temperature_c == (p.kind == Kind::R).then_some(26.85),
                "unique positive primitive and explicit 300K resistor required",
            )?;
        }
        require(
            self.states.iter().map(|s| s.index).collect::<BTreeSet<_>>() == (0..STATES).collect()
                && self
                    .states
                    .iter()
                    .map(|s| &s.expression)
                    .collect::<BTreeSet<_>>()
                    .len()
                    == STATES,
            "every state must have a unique oriented physical probe",
        )?;
        for s in &self.states {
            positive(s.scale_sqrt_j_per_si)?;
        }
        Ok(())
    }
    /// This assembly is the normalized physical KVL/KCL, not a fitted Y response.
    /// Bulk addition is done in the producer's operation order for exact source comparison.
    fn operator(&self, source_addition_order: bool) -> PassiveStateSpace {
        let n = STATES;
        let mut a = vec![0.; n * n];
        let mut b = vec![0.; n * 2];
        let mut c = vec![0.; 2 * n];
        for k in 0..SECTIONS {
            let main = 25 * k;
            let rdc = if source_addition_order {
                self.source_bulk_ohms
            } else {
                self.bulk_ohms.iter().sum()
            };
            a[main * n + main] -= rdc / self.main_h;
            for j in 0..TERMS {
                let other = main + 1 + j;
                for (row, u) in [
                    (main, 1. / self.main_h.sqrt()),
                    (other, -1. / self.skin_h[j].sqrt()),
                ] {
                    for (col, v) in [
                        (main, 1. / self.main_h.sqrt()),
                        (other, -1. / self.skin_h[j].sqrt()),
                    ] {
                        a[row * n + col] -= self.skin_ohms[j] * u * v;
                    }
                }
            }
            if k == 0 {
                b[main * 2] = 1. / self.main_h.sqrt();
                c[main] = b[main * 2];
            } else {
                let v = 200 + k - 1;
                let g = 1. / (self.main_h * self.cell_f).sqrt();
                a[main * n + v] += g;
                a[v * n + main] -= g;
            }
            if k + 1 == SECTIONS {
                b[main * 2 + 1] = -1. / self.main_h.sqrt();
                c[n + main] = b[main * 2 + 1];
            } else {
                let v = 200 + k;
                let g = 1. / (self.main_h * self.cell_f).sqrt();
                a[main * n + v] -= g;
                a[v * n + main] += g;
            }
        }
        let mut storage = vec![0.; n * n];
        for i in 0..n {
            storage[i * n + i] = 1.;
        }
        PassiveStateSpace {
            ports: 2,
            states: n,
            a,
            b,
            c,
            d: vec![0.; 4],
            e: vec![self.cell_f / 2., 0., 0., self.cell_f / 2.],
            storage,
            state_units: vec!["sqrt(J)".into(); n],
            minimum_hz: 1e8,
            maximum_hz: 14.01e9,
            dc_valid: true,
        }
    }
    fn verify_source(&self, source: &PassiveStateSpace) -> Result<()> {
        let expected = self.operator(true);
        require(
            serde_json::to_value(&expected)? == serde_json::to_value(source)?,
            "stored A/B/C/D/E/P/units/domain do not exactly equal the physical source equations",
        )?;
        let physical = self.operator(false);
        for (a, b) in expected.a.iter().zip(physical.a) {
            require(
                (a - b).abs() <= 4. * f64::EPSILON * a.abs().max(b.abs()),
                "split bulk addition exceeds declared binary64 roundoff",
            )?;
        }
        Ok(())
    }
    fn em_resistors(&self) -> Vec<String> {
        self.parts
            .iter()
            .filter(|p| p.kind == Kind::R)
            .map(|p| format!("XEM:{}", p.name))
            .collect()
    }
    fn noise_roster(&self) -> Vec<String> {
        let mut names = self.em_resistors();
        names.extend(
            [
                "RSOURCE",
                "RLOAD",
                "RE",
                "RCC",
                "RBB",
                "XQ:Rsub",
                "XQ:Rt",
                "XQ:Qnpn13G2",
            ]
            .map(str::to_string),
        );
        names
    }
    fn subcircuit(&self) -> String {
        let mut s = String::from(
            "* Exact positive physical realization; every EM R is explicitly 300K.\n.SUBCKT EM_N8_RLC P1 P2\n",
        );
        for p in &self.parts {
            s += &format!(
                "{} {} {} {:.17e}{}\n",
                p.name,
                p.positive,
                p.negative,
                p.value_si,
                if p.kind == Kind::R { " TEMP=26.85" } else { "" }
            );
        }
        s + ".ENDS EM_N8_RLC\n"
    }
    fn state_prints(&self) -> String {
        self.states
            .iter()
            .map(|s| {
                let tail = &s.expression[1..];
                format!(
                    "+ {}R{} {}I{}\n",
                    &s.expression[..1],
                    tail,
                    &s.expression[..1],
                    tail
                )
            })
            .collect()
    }
    fn ac_deck(&self, port: usize) -> String {
        format!(
            "Positive RLC port {} source-operator sanity (not physical qualification)\nVP1 P1 0 DC 0 AC {}\nVP2 P2 0 DC 0 AC {}\nXEM P1 P2 EM_N8_RLC\n.include \"em-rlc.inc\"\n.options device temp=27\n.OP\n{}.AC DATA=FROZEN_RF\n.PRINT AC FORMAT=NOINDEX PRECISION=17 VR(P1) VI(P1) VR(P2) VI(P2) IR(VP1) II(VP1) IR(VP2) II(VP2)\n{}.END\n",
            port + 1,
            usize::from(port == 0),
            usize::from(port == 1),
            frequency_table(),
            self.state_prints()
        )
    }
    fn noise_deck(&self) -> String {
        let mut s = String::from(
            "Original IHP plus exact positive n8 RLC stationary noise\n.lib \"cards/cornerHBT.lib\" hbt_typ\nVCC vcc 0 1.4\nVBB vbb 0 1.16\nVSIG vin 0 DC 0 AC 1\nRSOURCE vin nin 50 TEMP=26.85\nCINPUT nin b 1e-9\nCOUTPUT c out 1e-9\nRLOAD load 0 50 TEMP=26.85\nRCC vcc cc 0.001 TEMP=26.85\nLCC cc c 1e-7\nRBB vbb bb 0.001 TEMP=26.85\nLBB bb b 1e-7\nVIC c cq 0\nRE e 0 100 TEMP=26.85\nXQ cq b e 0 npn13G2 Nx=4\nVP1 out ep1 0\nVP2 load ep2 0\nXEM ep1 ep2 EM_N8_RLC\n.include \"em-rlc.inc\"\n.options device temp=27\n.options nonlin reltol=1e-11 abstol=1e-15\n.OP\n",
        );
        s += &frequency_table();
        s += ".NOISE V(load) VSIG DATA=FROZEN_RF\n.PRINT NOISE FORMAT=NOINDEX PRECISION=17 INOISE ONOISE VR(load) VI(load)\n";
        for name in self.noise_roster() {
            s += &format!("+ DNO({name})\n");
        }
        for primitive in check::INTRINSIC_TYPES {
            s += &format!("+ DNO(XQ:Qnpn13G2,{primitive})\n");
        }
        s + ".END\n"
    }
    fn dc_deck(&self, binding: &Value) -> Result<String> {
        let noise = self.noise_deck();
        let mut s = noise
            .split_once(".DATA FROZEN_RF\n")
            .ok_or("fixed DC prefix")?
            .0
            .to_string();
        s += ".PRINT DC FORMAT=NOINDEX PRECISION=17\n";
        for row in binding["rows"]
            .as_array()
            .ok_or("full state binding rows")?
        {
            s += &format!(
                "+ {}\n",
                row["native_column"]
                    .as_str()
                    .ok_or("native state expression")?
            );
        }
        Ok(s + ".END\n")
    }
}
fn frequency_table() -> String {
    let mut s = String::from(".DATA FROZEN_RF\n+ FREQ\n");
    for f in FREQUENCIES {
        s += &format!("+ {f:.17e}\n");
    }
    s + ".ENDDATA\n"
}

/// Resolve only the selected original hbt_typ section. Inactive statistical
/// sections are preserved verbatim and are not falsely treated as loaded files.
fn original_cards(directory: &Path) -> Result<Vec<(String, Vec<u8>)>> {
    let mut files = Vec::new();
    for name in [
        "cornerHBT.lib",
        "sg13g2_hbt_mod.lib",
        "LICENSE-IHP-ORIGINAL",
        "PROVENANCE.md",
        "INCLUDE_CLOSURE.json",
    ] {
        let bytes = bounded_read(&directory.join(name))?;
        require(
            bytes == bounded_read(&Path::new(ORIGINAL_CARDS).join(name))?,
            "card/license/provenance/include closure differs byte-for-byte from retained qualified original",
        )?;
        files.push((name.to_string(), bytes));
    }
    let corner = &files[0].1;
    let model = &files[1].1;
    // Original comments contain legacy non-UTF8 bytes. Decode one-to-one only
    // for ASCII directive checks; emitted originals are the unchanged bytes.
    let lexical = |bytes: &[u8]| bytes.iter().map(|b| char::from(*b)).collect::<String>();
    validate_card_closure(&lexical(corner), &lexical(model))?;
    Ok(files)
}
fn validate_card_closure(corner: &str, model: &str) -> Result<()> {
    let mut selected = false;
    let mut count = 0;
    let mut includes = Vec::new();
    for line in corner.lines() {
        let t = line.trim();
        if t.starts_with('*') {
            continue;
        }
        let words = t.split_whitespace().collect::<Vec<_>>();
        if words
            .first()
            .is_some_and(|w| w.eq_ignore_ascii_case(".lib"))
        {
            require(
                !selected && words.len() == 2,
                "unexpected nested/external .lib in corner closure",
            )?;
            selected = words[1].eq_ignore_ascii_case("hbt_typ");
            if selected {
                count += 1;
            }
        } else if words
            .first()
            .is_some_and(|w| w.eq_ignore_ascii_case(".endl"))
        {
            if selected {
                require(
                    words.len() == 2 && words[1].eq_ignore_ascii_case("hbt_typ"),
                    "selected original .ENDL identity required",
                )?;
            }
            selected = false;
        } else if selected
            && words.first().is_some_and(|w| {
                w.eq_ignore_ascii_case(".include") || w.eq_ignore_ascii_case(".inc")
            })
        {
            require(words.len() == 2, "literal original include required")?;
            includes.push(words[1]);
        }
    }
    require(
        !selected && count == 1 && includes == ["sg13g2_hbt_mod.lib"],
        "exact selected original hbt_typ include closure required",
    )?;
    for line in model.lines() {
        let token = line.split_whitespace().next().unwrap_or("");
        require(
            ![".include", ".inc", ".lib"]
                .iter()
                .any(|s| token.eq_ignore_ascii_case(s)),
            "model introduces an unbound external include",
        )?;
    }
    let compact = model.split_whitespace().collect::<String>();
    require(
        model.contains(".subckt npn13G2 c b e bn")
            && compact.contains("Rtt0R=1e9")
            && model.contains("Qnpn13G2")
            && model.contains("level = 12"),
        "original VBIC/thermal wrapper closure required",
    )
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PassiveRow {
    frequency_hz: f64,
    columns: Vec<PassiveColumn>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
struct PassiveColumn {
    state: Vec<Fourier>,
    entering_current_a: Vec<Fourier>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
struct NoiseRow {
    frequency_hz: f64,
    total_two_sided_v2_hz: f64,
    em_two_sided_v2_hz: f64,
    gain: Fourier,
    intrinsic_two_sided_v2_hz: std::collections::BTreeMap<String, f64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
struct References {
    passive: Vec<PassiveRow>,
    noise: Vec<NoiseRow>,
    dc_state: Vec<f64>,
    state_scales: Vec<f64>,
    dc_residual: f64,
    source_model: PassiveStateSpace,
    rlc: Rlc,
}
fn full_state_binding(refs: &References) -> Result<Value> {
    let original_path = Path::new(ORIGINAL_CARDS)
        .parent()
        .ok_or("retained source root")?
        .join("source/FULL230_STATE_READBACK_BINDING.json");
    let old: Value = serde_json::from_slice(&bounded_read(&original_path)?)?;
    let core = old["rows"]
        .as_array()
        .ok_or("original full-state binding")?;
    require(
        core.len() == 230 && refs.dc_state.len() == 230 && refs.state_scales.len() == 230,
        "complete physical230 state binding required",
    )?;
    let mut rows = core[..23].to_vec();
    for (i, row) in rows.iter_mut().enumerate() {
        require(
            row["rust_physical_index"] == i && row["physical_multiplier"] == 1.,
            "original core state order or multiplier changed",
        )?;
        row["expected_DC_physical"] = json!(refs.dc_state[i]);
        row["physical_state_scale"] = json!(refs.state_scales[i]);
    }
    rows.extend(refs.rlc.states.iter().map(|s|json!({"rust_physical_index":23+s.index,
        "native_column":s.expression.to_ascii_lowercase(),"physical_multiplier":s.scale_sqrt_j_per_si,
        "physical_state_scale":refs.state_scales[23+s.index],"expected_DC_physical":refs.dc_state[23+s.index]})));
    Ok(
        json!({"dimension":230,"rows":rows,"original_core_binding_source":original_path,
        "native_DC":"separate fresh DC-only .OP/-r full solution required; aliases bind original card states, sqrt(L)*I and sqrt(C)*V bind physical RLC states",
        "auxiliary":"VIN and CQ/CC/BB/EP1/EP2 and zero-sense branches are additional algebraic native unknowns; not new physical state coordinates",
        "native_fresh_DC_gate":"All230 physical coordinates, source-scaled original DC residual<=1e-9 and coordinate error/state_scale<=1e-6, compared with fresh source DC; retain raw .OP and alias/name inventory"}),
    )
}

fn prepare(
    model_path: &Path,
    composition_path: &Path,
    cards_path: &Path,
    output: &Path,
) -> Result<()> {
    prepare_profile(
        model_path,
        composition_path,
        cards_path,
        output,
        Representation::DirectRlc,
    )
}

fn prepare_profile(
    model_path: &Path,
    composition_path: &Path,
    cards_path: &Path,
    output: &Path,
    representation: Representation,
) -> Result<()> {
    require(!output.exists(), "new output directory required")?;
    let model_bytes = bounded_read(model_path)?;
    let composition_bytes = bounded_read(composition_path)?;
    retained_source(&model_bytes, &composition_bytes)?;
    let source: PlanarCoaxReduction = serde_json::from_slice(&model_bytes)?;
    let composition: Value = serde_json::from_slice(&composition_bytes)?;
    let rlc = Rlc::from_reduction(&source)?;
    let cards = original_cards(cards_path)?;
    let references = reference::prepare(&source, &composition, &rlc)?;
    let state_binding = full_state_binding(&references)?;
    let mut files = vec![
        ("source-model.json".to_string(), model_bytes),
        ("source-composition.json".into(), composition_bytes),
        (
            "references.json".into(),
            serde_json::to_vec_pretty(&references)?,
        ),
        (
            "FULL230_STATE_READBACK_BINDING.json".into(),
            serde_json::to_vec_pretty(&state_binding)?,
        ),
    ];
    files.extend(physical_files(&rlc, &state_binding, representation)?);
    for (name, bytes) in cards {
        files.push((format!("cards/{name}"), bytes));
    }
    let mut manifest = json!({
        "schema":"metaclaw.positive-rlc-native-preparation/1","native_go":false,
        "status":"source/operator preparation only; no native launch or qualification",
        "source_model":model_path,"source_composition":composition_path,"frequency_hz":FREQUENCIES,
        "byte_for_byte_original_closure":ORIGINAL_CARDS,"retained_model_and_composition":ORIGINAL_N8,
        "native_topology_preflight":{"passive_unknowns_predicted":419,"coupled_unknowns_predicted":448,
            "native_unknowns_ceiling":512,"actual_names_readback_required":true,
            "derivation":"215 internal EM nodes +200 inductor branches; coupled33 external/device/branch unknowns. Passive2 port nodes+2 V branches+415EM=419. No assumption from Rust230-state count."},
        "source_arrays_exact":true,"states":207,"core_states":23,"total_states":230,
        "em_parts":{"R":208,"L":200,"C":9},"native_resistor_entities":215,"native_DNO_device_groups":216,
        "additional_native_intrinsic_DNO_columns":15,"native_independent_noise_primitives":230,
        "rust_noise_channels":221,"resource_limits":LIMITS,
        "invocations":[
            {"id":"topology-inventories","deck":"coupled-noise.cir","options":["-namesfile","native-names.txt","-noise_names_file","noise-names.txt"],"seconds_max":5,"analysis":"NONE; both inventory flags return DONE before solve"},
            {"id":"fresh-full-DC","deck":"coupled-dc.cir","options":["-a","-r","native-dc.raw"],"seconds_max":5},
            {"id":"passive-port1","deck":"passive-port1.cir","options":[],"seconds_max":30},
            {"id":"passive-port2","deck":"passive-port2.cir","options":[],"seconds_max":30},
            {"id":"full-NOISE","deck":"coupled-noise.cir","options":[],"seconds_max":30,"forbidden_options":["-r","-namesfile","-noise_names_file"]}],
        "budget":{"allocation":"existing whole-coupled circuit allocation only","completed_launches":9,"amended_launch_ceiling":14,
            "charged_engine_seconds_before":101.361,"cumulative_engine_seconds_ceiling":240.,"new_case_count":5,
            "case_engine_seconds_max_in_order":[5,5,30,30,30],"new_engine_seconds_max":100.,"native_cpu_ids":[8,9],"job_committed_bytes_max":2147483648_u64,
            "artifact_bytes_max":MAX_OUTPUT,"automatic_retry":false,"GPU":false},
        "grammar":{"primary":"https://xyce.sandia.gov/download/1756/?tmstv=1752177428","sections":"p114-115 AC DATA and NOINDEX; p118 Fig7-22 NOISE DATA; p119 NOINDEX; p121 Fig7-24 noise inventory",
            "retained_users_PDF":"tmp/nonlinear-rf-closure-20261104/device/oscillator-reference-proposal/xyce-users-7.10.pdf",
            "complex_print_primary":"https://xyce.sandia.gov/download/2068/?tmstv=1754510749","complex_print_section":"p132-134: VR/VI, IR/II, V/L branch currents, hierarchical DNO and N() aliases",
            "retained_reference_PDF":"tmp/nonlinear-rf-closure-20261104/device/oscillator-reference-proposal/xyce-reference-7.10.pdf",
            "pinned_engine":"Xyce 7.10","pinned_execution_of_this_table":"PENDING; no native acceptance inferred from documentation"},
        "conventions":{"raw_native":"one-sided V^2/Hz; original ONOISE/INOISE/DNO preserved including Rt",
            "rust":"two-sided V^2/Hz; compare raw native totals against twice Rust totals",
            "EM_and_external_R_temperature_k":300.,"original_VBIC_and_wrapper_temperature_k":300.15,
            "native_resistor_k":1.3806226e-23,"Rust_passive_k":1.380649e-23,"intrinsic_VBIC_committee_k":1.380662e-23,
            "fixed_passive_k_ratio":K_RATIO,"no_total_scaling_fitting_or_Rt_subtraction":true},
        "gates":check::gates(),"native_noise_inventory_required":true,
        "output_contract":{"inventory_source":"https://raw.githubusercontent.com/Xyce/Xyce/Release-7.10.0/src/CircuitPKG/N_CIR_Xyce.C",
            "inventory_lines":"1138-1174: both -namesfile and -noise_names_file share one topology-only invocation, then return DONE",
            "raw_override_source":"https://raw.githubusercontent.com/Xyce/Xyce/Release-7.10.0/src/IOInterfacePKG/N_IO_OutputMgr.C",
            "raw_override_lines":"522-569 and709-742: -r bypasses ordinary NOISE outputter; separate DC-only raw invocation required",
            "no_SAVE_substitute":"N_IO_InitialConditions.C:369-376 skips BRANCH currents and uses default stream precision",
            "no_multi_analysis_or_STEP_assumption":true},
        "original_intrinsic_noise_model":{"type":"NPN level12 ADMSvbic13_4t","noise_types":check::INTRINSIC_TYPES,
            "source":"https://raw.githubusercontent.com/Xyce/Xyce/Release-7.10.0/src/DeviceModelPKG/ADMS/N_DEV_ADMSvbic13_4t.C",
            "lines":"8301-8394 getNumNoiseSources/setupNoiseSources;9661-9670 level12 registration",
            "inventory_normalization_source":"https://raw.githubusercontent.com/Xyce/Xyce/Release-7.10.0/src/AnalysisPKG/N_ANP_NOISE.C",
            "inventory_lines":"2066-2090 and2111-2117; remove prefix, lower-case/removeBadChars; no added _0 suffix",
            "native_inventory_readback":"PENDING; exact source whitelist frozen before launch"},
        "raw_DC_required":"Separate coupled-dc.cir invocation with .OP/-a/-r native-dc.raw; compare all230 physical states before interpreting noise. NOISE invocation must omit raw/name flags to retain all DNOs.",
        "source_proof":"Rj*s/(s+p)=Rj || (s*Rj/p); zL=sqrt(L)*I and zC=sqrt(C)*V. P=I. Endcaps remain E.",
        "thermal_proof":"Each independent physical R contributes two-sided 2*k*T*R*u*u^T. Summing all208 equals k*T*(-A-A^T); equal-T series bulk resistors have the same forcing direction. No resistor is omitted.",
        "binary64_policy":"All stored matrices match reconstruction exactly in producer operation order. Splitting bulk R can change addition by at most4eps relative; no coefficient fitted or altered.",
        "limitations":["stationary DC-bias noise only","no periodic noise or physical/HFSS qualification","Rt wrapper is unrepresented by Rust and must satisfy its separate bound without subtraction"],
        "files":files.iter().map(|(name,data)|json!({"path":name,"bytes":data.len()})).collect::<Vec<_>>()
    });
    if representation == Representation::GroundedTransformer {
        manifest["schema"] = json!("metaclaw.grounded-transformer-native-preparation/1");
        manifest["representation_profile"] = json!(transformer::PROFILE);
        manifest["native_topology_preflight"] = json!({"passive_unknowns_predicted":1251,
            "coupled_unknowns_predicted":1280,"native_unknowns_ceiling":1280,
            "actual_names_readback_required":true,
            "exact_name_roster":"GROUNDED_NATIVE_NAME_ROSTER.json",
            "derivation":"Original native counts419/448 plus208 secondary nodes,208 primary sense nodes,208 independent sense branches and208 E branches. F adds no branch unknown. Physical states remain207/230."});
        manifest["invocations"][1]["options"] = json!(["-r", "native-dc.raw"]);
        manifest["budget"] = json!({"allocation":"existing whole-coupled circuit allocation only",
            "completed_launches":15,"amended_launch_ceiling":20,
            "charged_engine_seconds_before":103.02001320008561,
            "cumulative_engine_seconds_ceiling":240.,"new_case_count":5,
            "case_engine_seconds_max_in_order":[5,5,30,30,30],"new_engine_seconds_max":100.,
            "native_cpu_ids":[8,9],"job_committed_bytes_max":2147483648_u64,
            "artifact_bytes_max":MAX_OUTPUT,"automatic_retry":false,"GPU":false});
        manifest["raw_DC_required"] = json!(
            "Separate coupled-dc.cir .OP/-r native-dc.raw, native binary64:1280 unknowns plus one sweep value. Strict header/byte length/name order/finite readback, all230 physical states and original residual gate required before interpreting noise. No -a or raw/name flags on NOISE."
        );
        manifest["transformer_proof"] = transformer::metadata();
        manifest["noise_primitive_accounting"] = transformer::noise_accounting();
        manifest["solver_policy"] = json!(
            "LINSOL-AC TYPE=LAPACK; outer TR_SCALE/AMD/BTF/GLOBAL_AMD/GLOBAL_BTF/PARTITION/SINGLETON_FILTER all0; no output dumps, fitting or state correction"
        );
        manifest["prior_failures_retained"] = json!([
            "J:/MetaClaw/Experiments/nonlinear-rf-closure-20261104/positive-rlc-native-20261105T145050.512931Z",
            "J:/MetaClaw/Experiments/nonlinear-rf-closure-20261104/positive-rlc-lapack-native-20261105T153457.018184Z",
            "J:/MetaClaw/Experiments/nonlinear-rf-closure-20261104/positive-rlc-matrix-native-20261105T155327.358824Z"
        ]);
    }
    files.push((
        "PREPARATION.json".into(),
        serde_json::to_vec_pretty(&manifest)?,
    ));
    require(
        files.iter().map(|(_, v)| v.len()).sum::<usize>() <= MAX_OUTPUT,
        "prepared closure exceeds16MiB",
    )?;
    fs::create_dir(output)?;
    fs::create_dir(output.join("cards"))?;
    for (name, bytes) in files {
        write_new(&output.join(name), &bytes)?;
    }
    println!(
        "Prepared 5 invocations, 208 positive EM resistors, 207 physical states; native GO=false: {}",
        output.display()
    );
    Ok(())
}
pub fn run() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    match args.first().and_then(|v|v.to_str()) {
        Some("prepare") if args.len()==5 => prepare(Path::new(&args[1]),Path::new(&args[2]),Path::new(&args[3]),Path::new(&args[4])),
        Some("prepare-grounded-transformer") if args.len()==5 => prepare_profile(Path::new(&args[1]),Path::new(&args[2]),Path::new(&args[3]),Path::new(&args[4]),Representation::GroundedTransformer),
        Some("check") if args.len()==7 => check::run(Path::new(&args[1]),Path::new(&args[2]),Path::new(&args[3]),Path::new(&args[4]),Path::new(&args[5]),Path::new(&args[6])),
        Some("check-grounded-transformer") if args.len()==8 => check::run_grounded(Path::new(&args[1]),Path::new(&args[2]),Path::new(&args[3]),Path::new(&args[4]),Path::new(&args[5]),Path::new(&args[6]),Path::new(&args[7])),
        _=>Err("usage: coax-positive-rlc prepare|prepare-grounded-transformer MODEL.json COMPOSITION.json ORIGINAL_CARDS_DIRECTORY NEW_DIRECTORY | check PREPARED_DIRECTORY PORT1.prn PORT2.prn NOISE.prn NOISE_NAMES.txt NEW_REPORT.json | check-grounded-transformer PREPARED_DIRECTORY PORT1.prn PORT2.prn NOISE.prn NOISE_NAMES.txt NATIVE_NAMES.txt NEW_REPORT.json".into())
    }
}
