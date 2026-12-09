//! Original MetaClaw learning tools: skill gallery, challenge papers,
//! terminology, the 27 RF calculators and a pasted-Touchstone Smith chart.
//! Pure state, requests, response checks and HTML. Requests reach the paired
//! visitor runtime only from explicit buttons; nothing here starts a model or solver.
use crate::view::{escape, pretty};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
    sync::OnceLock,
};

pub const STORAGE_KEY: &str = "metahz.learning-tools.v1";
const MAX_TEXT: usize = 4096;
const MAX_CHAT: usize = 2000;
const MAX_CONFIG: usize = 64 * 1024;
/// The shared fetch refuses bodies over 2 MiB; leave room for the envelope.
pub const MAX_TOUCHSTONE: usize = 2 * 1024 * 1024 - 1024;
const MAX_SAVED_TOUCHSTONE: usize = 1024 * 1024;
const MAX_TABLE_ROWS: usize = 2001;

/// Page id, route and label. The parent registers the routes.
pub const PAGES: [(&str, &str, &str); 5] = [
    ("tools-gallery", "/learning/gallery", "Skill gallery"),
    (
        "tools-challenges",
        "/learning/challenges",
        "Challenges & papers",
    ),
    ("tools-terminology", "/learning/terminology", "Terminology"),
    (
        "tools-calculators",
        "/learning/calculators",
        "RF calculators",
    ),
    (
        "tools-touchstone",
        "/learning/touchstone",
        "Touchstone viewer",
    ),
];
pub fn page_for_path(path: &str) -> Option<&'static str> {
    let path = path.trim_end_matches('/');
    PAGES.iter().find(|p| p.1 == path).map(|p| p.0)
}
pub fn path_for_page(page: &str) -> Option<&'static str> {
    PAGES.iter().find(|p| p.0 == page).map(|p| p.1)
}

// ---------------------------------------------------------------------------
// Original calculator templates (python/simulation/rf_calculator_catalog.py)

static METALS: [&str; 6] = ["copper", "aluminum", "gold", "silver", "steel", "tin"];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Number,
    Integer,
    Choice(&'static [&'static str]),
    Text,
    Impedance,
    Stages,
    Angles,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    pub key: &'static str,
    pub title: String,
    pub unit: &'static str,
    pub kind: Kind,
    pub minimum: Option<f64>,
    pub maximum: Option<f64>,
    /// JSON Schema `exclusiveMinimum: 0`.
    pub positive: bool,
    pub required: bool,
    pub default: Option<Value>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Calculator {
    pub id: &'static str,
    pub title: String,
    pub description: String,
    pub fields: Vec<Field>,
    /// Conversion calculators submit exactly one of these inputs.
    pub conversions: &'static [&'static str],
    pub example: Value,
}
#[derive(Clone, Copy)]
enum Arg {
    Required,
    Optional,
    Number(f64),
    Integer(i64),
    Text(&'static str),
}

fn titled(s: &str) -> String {
    s.split('_')
        .filter(|w| !w.is_empty())
        .map(|w| {
            let mut c = w.chars();
            c.next()
                .map(|f| {
                    f.to_uppercase()
                        .chain(c.flat_map(char::to_lowercase))
                        .collect()
                })
                .unwrap_or_default()
        })
        .collect::<Vec<String>>()
        .join(" ")
}
fn property(key: &'static str) -> Field {
    let number = |title: &str, unit: &'static str, minimum, maximum, positive| Field {
        key,
        title: title.into(),
        unit,
        kind: Kind::Number,
        minimum,
        maximum,
        positive,
        required: false,
        default: None,
    };
    let integer = |title: &str, minimum: f64, maximum: f64| Field {
        kind: Kind::Integer,
        ..number(title, "", Some(minimum), Some(maximum), false)
    };
    let choice = |title: &str, values: &'static [&'static str]| Field {
        kind: Kind::Choice(values),
        ..number(title, "", None, None, false)
    };
    let level =
        |title: &str, unit: &'static str| number(title, unit, Some(-300.), Some(300.), false);
    let positive = |title: &str, unit: &'static str| number(title, unit, None, None, true);
    match key {
        "eps_r" => number("Relative permittivity", "", Some(1.), Some(1000.), false),
        "z0" => positive("Reference impedance", "ohm"),
        "z0_target" => positive("Target impedance", "ohm"),
        "target_ohm" => number("Target impedance", "ohm", Some(0.001), Some(10000.), false),
        "solve_for" => choice("Dimension to solve", &["width", "gap"]),
        "topology" => choice("Matching topology (L only)", &["L"]),
        "filter_type" => choice(
            "Filter type",
            &["lowpass", "highpass", "bandpass", "bandstop"],
        ),
        "response" => choice("Prototype response", &["butterworth", "chebyshev"]),
        "order" => integer("Filter order", 1., 9.),
        "metal" => choice("Conductor", &METALS),
        "model" => choice(
            "Indoor environment",
            &["InH", "office", "residential", "commercial"],
        ),
        "n_elements" => integer("Number of elements", 1., 4096.),
        "n_rows" => integer("Rows", 1., 128.),
        "n_cols" => integer("Columns", 1., 128.),
        "n_floors" => integer("Floors penetrated", 0., 100.),
        "n_chirps" => integer("Chirps", 1., 1000000.),
        "spacing_wl" => number("Element spacing", "wavelength", None, Some(100.), true),
        "element_efficiency" => number("Element efficiency", "", Some(0.), Some(1.), true),
        "vswr" => number("Voltage standing-wave ratio", "", Some(1.), None, false),
        "return_loss_db" => number("Return loss", "dB", Some(0.), Some(300.), false),
        "gamma" => number(
            "Reflection coefficient magnitude",
            "",
            Some(0.),
            Some(1.),
            false,
        ),
        "watts" => positive("Power", "W"),
        "pt_w" => positive("Transmit power", "W"),
        "rcs_m2" => positive("Radar cross section", "m²"),
        "temp_k" => positive("Temperature", "K"),
        "velocity_mps" => number(
            "Radial velocity",
            "m/s",
            Some(-299792458.),
            Some(299792458.),
            false,
        ),
        "z_load" => Field {
            kind: Kind::Impedance,
            ..number("Load impedance", "", None, None, false)
        },
        "stages" => Field {
            kind: Kind::Stages,
            ..number("Noise cascade stages", "", Some(1.), Some(32.), false)
        },
        "angles_deg" => Field {
            kind: Kind::Angles,
            default: Some(json!((-90..=90).collect::<Vec<i64>>())),
            ..number("Scan angles", "deg", Some(-90.), Some(90.), false)
        },
        "w_mm" | "width_mm" => positive("Trace width", "mm"),
        "gap_mm" => positive("Gap", "mm"),
        "h_mm" | "height_mm" => positive("Substrate height", "mm"),
        "wavelength_mm" => positive("Wavelength", "mm"),
        "minimum_mm" => positive("Minimum synthesis dimension", "mm"),
        "maximum_mm" => positive("Maximum synthesis dimension", "mm"),
        "t_mm" => number("Conductor thickness", "mm", Some(0.), None, false),
        "freq_ghz" => positive("Frequency", "GHz"),
        "center_freq_ghz" => positive("Center frequency", "GHz"),
        "bw_ghz" | "bandwidth_ghz" => positive("Bandwidth", "GHz"),
        "bw_hz" | "bandwidth_hz" => positive("Bandwidth", "Hz"),
        "distance_m" => positive("Distance", "m"),
        "ht_m" => positive("Transmit antenna height", "m"),
        "hr_m" => positive("Receive antenna height", "m"),
        "chirp_duration_us" => positive("Chirp duration", "µs"),
        "theta_steer_deg" | "theta_scan_deg" | "theta_in_deg" | "theta_out_deg" => number(
            &titled(key.trim_end_matches("_deg")),
            "deg",
            Some(-90.),
            Some(90.),
            false,
        ),
        "phi_in_deg" | "phi_out_deg" | "angle_deg" => number(
            &titled(key.trim_end_matches("_deg")),
            "deg",
            Some(-360.),
            Some(360.),
            false,
        ),
        "tx_power_dbm" => level("Transmit power", "dBm"),
        "dbm" => level("Power", "dBm"),
        "tx_gain_dbi" | "gt_dbi" => level("Transmit antenna gain", "dBi"),
        "rx_gain_dbi" | "gr_dbi" => level("Receive antenna gain", "dBi"),
        "snr_db" => level("Signal to noise ratio", "dB"),
        "snr_min_db" => level("Required SNR", "dB"),
        "ris_gain_db" => level("RIS gain", "dB"),
        _ => number(
            &titled(key.trim_end_matches("_db")),
            "dB",
            Some(0.),
            Some(300.),
            false,
        ),
    }
}
fn impedance_fields() -> [Field; 2] {
    let mut real = property("z0");
    real.key = "real";
    real.title = "Resistance".into();
    real.required = true;
    let mut imag = property("t_mm");
    imag.key = "imag";
    imag.title = "Reactance".into();
    imag.unit = "ohm";
    imag.minimum = None;
    imag.required = true;
    [real, imag]
}
fn stage_fields() -> [Field; 3] {
    let name = Field {
        key: "name",
        title: "Stage name".into(),
        unit: "",
        kind: Kind::Text,
        minimum: None,
        maximum: None,
        positive: false,
        required: false,
        default: Some(json!("Stage")),
    };
    let gain = Field {
        key: "gain_db",
        title: "Gain".into(),
        unit: "dB",
        kind: Kind::Number,
        minimum: Some(-100.),
        maximum: Some(100.),
        required: true,
        default: None,
        ..name.clone()
    };
    let nf = Field {
        key: "nf_db",
        title: "Noise figure".into(),
        minimum: Some(0.),
        ..gain.clone()
    };
    [name, gain, nf]
}

type Signature = (&'static str, &'static str, &'static [(&'static str, Arg)]);
const SIGNATURES: &[Signature] = {
    use Arg::{Integer as I, Number as N, Optional as O, Required as R, Text as T};
    &[
        (
            "grounded_coplanar_waveguide",
            "Grounded coplanar waveguide Z0 and effective permittivity (width, gap, height in mm)",
            &[
                ("width_mm", R),
                ("gap_mm", R),
                ("height_mm", R),
                ("eps_r", R),
            ],
        ),
        (
            "grounded_coplanar_synthesis",
            "Synthesize grounded coplanar width or gap for a target impedance",
            &[
                ("target_ohm", R),
                ("height_mm", R),
                ("eps_r", R),
                ("solve_for", T("width")),
                ("width_mm", O),
                ("gap_mm", O),
                ("minimum_mm", N(0.001)),
                ("maximum_mm", N(100.0)),
            ],
        ),
        (
            "microstrip_impedance",
            "Microstrip trace impedance from width, height, εr",
            &[
                ("w_mm", R),
                ("h_mm", R),
                ("eps_r", R),
                ("t_mm", N(0.035)),
                ("freq_ghz", R),
            ],
        ),
        (
            "microstrip_width",
            "Microstrip width for target impedance",
            &[
                ("z0_target", R),
                ("h_mm", R),
                ("eps_r", R),
                ("t_mm", N(0.035)),
            ],
        ),
        (
            "impedance_matching",
            "L-network seed with evaluated rounded-component reflection",
            &[
                ("z_load", R),
                ("z0", N(50.0)),
                ("freq_ghz", R),
                ("topology", T("L")),
            ],
        ),
        (
            "free_space_path_loss",
            "FSPL from frequency and distance",
            &[("freq_ghz", R), ("distance_m", R)],
        ),
        (
            "link_budget",
            "Complete RF link budget",
            &[
                ("tx_power_dbm", R),
                ("tx_gain_dbi", R),
                ("rx_gain_dbi", R),
                ("freq_ghz", R),
                ("distance_m", R),
                ("cable_loss_db", I(0)),
                ("fade_margin_db", I(0)),
                ("misc_loss_db", I(0)),
            ],
        ),
        (
            "noise_figure_cascade",
            "Friis cascaded noise figure",
            &[("stages", R)],
        ),
        (
            "filter_synthesis",
            "LC filter component synthesis (lowpass/highpass/bandpass/bandstop)",
            &[
                ("filter_type", R),
                ("response", R),
                ("order", R),
                ("freq_ghz", R),
                ("z0", N(50.0)),
                ("ripple_db", N(0.5)),
                ("bw_ghz", O),
            ],
        ),
        (
            "wavelength_freq",
            "Frequency ↔ wavelength conversion",
            &[("freq_ghz", O), ("wavelength_mm", O), ("eps_r", N(1.0))],
        ),
        (
            "skin_depth",
            "Skin depth in metals at frequency",
            &[("freq_ghz", R), ("metal", T("copper"))],
        ),
        (
            "radar_range",
            "Monostatic radar range equation",
            &[
                ("pt_w", R),
                ("gt_dbi", R),
                ("gr_dbi", R),
                ("freq_ghz", R),
                ("rcs_m2", R),
                ("snr_min_db", I(13)),
                ("bw_hz", N(1e6)),
                ("nf_db", I(5)),
                ("losses_db", I(3)),
            ],
        ),
        (
            "vswr_return_loss",
            "VSWR ↔ return loss ↔ Γ conversion",
            &[("vswr", O), ("return_loss_db", O), ("gamma", O)],
        ),
        (
            "dbm_watts",
            "dBm ↔ Watts conversion",
            &[("dbm", O), ("watts", O)],
        ),
        (
            "thermal_noise",
            "Thermal noise floor (kTBF)",
            &[("bw_hz", R), ("temp_k", N(290.0)), ("nf_db", I(0))],
        ),
        (
            "array_factor",
            "Phased array factor magnitude at a scan angle",
            &[
                ("n_elements", R),
                ("spacing_wl", R),
                ("theta_steer_deg", R),
                ("theta_scan_deg", R),
            ],
        ),
        (
            "beam_pattern_cut",
            "Full beam pattern cut -90 to +90 deg (AF_dB array)",
            &[
                ("n_elements", R),
                ("spacing_wl", R),
                ("theta_steer_deg", R),
                ("angles_deg", O),
            ],
        ),
        (
            "shannon_capacity",
            "Shannon channel capacity C = B*log2(1+SNR)",
            &[("bandwidth_hz", R), ("snr_db", R)],
        ),
        (
            "doppler_shift",
            "Doppler frequency shift fd = f*v*cos(θ)/c",
            &[("freq_ghz", R), ("velocity_mps", R), ("angle_deg", I(0))],
        ),
        (
            "ris_phase_profile",
            "RIS element phase profile for anomalous reflection",
            &[
                ("n_rows", R),
                ("n_cols", R),
                ("spacing_wl", R),
                ("theta_in_deg", R),
                ("phi_in_deg", R),
                ("theta_out_deg", R),
                ("phi_out_deg", R),
            ],
        ),
        (
            "itu_indoor_path_loss",
            "ITU-R P.1238 indoor path loss model",
            &[
                ("freq_ghz", R),
                ("distance_m", R),
                ("n_floors", I(0)),
                ("model", T("InH")),
            ],
        ),
        (
            "two_ray_path_loss",
            "Two-ray ground reflection path loss model",
            &[("freq_ghz", R), ("distance_m", R), ("ht_m", R), ("hr_m", R)],
        ),
        (
            "thermal_noise_sensitivity",
            "Minimum detectable signal = kTB + NF + SNR_min",
            &[("bandwidth_hz", R), ("nf_db", R), ("snr_min_db", R)],
        ),
        (
            "fmcw_range_resolution",
            "FMCW radar range resolution = c/(2*BW)",
            &[("bandwidth_ghz", R)],
        ),
        (
            "fmcw_velocity_resolution",
            "FMCW Doppler velocity resolution and max unambiguous velocity",
            &[
                ("center_freq_ghz", R),
                ("chirp_duration_us", R),
                ("n_chirps", I(1)),
            ],
        ),
        (
            "friis_transmission",
            "Friis transmission equation Pr = Pt + Gt + Gr - FSPL + RIS_gain",
            &[
                ("tx_power_dbm", R),
                ("gt_dbi", R),
                ("gr_dbi", R),
                ("freq_ghz", R),
                ("distance_m", R),
                ("ris_gain_db", N(0.0)),
            ],
        ),
        (
            "ris_element_gain",
            "RIS passive beamforming gain G = N² * η",
            &[
                ("n_rows", R),
                ("n_cols", R),
                ("spacing_wl", N(0.5)),
                ("element_efficiency", N(0.8)),
            ],
        ),
    ]
};
fn example(id: &str) -> Value {
    match id {
        "grounded_coplanar_waveguide" => {
            json!({"width_mm":1.5,"gap_mm":0.3,"height_mm":1.6,"eps_r":4.4})
        }
        "grounded_coplanar_synthesis" => {
            json!({"target_ohm":50,"gap_mm":0.3,"height_mm":1.6,"eps_r":4.4,"solve_for":"width"})
        }
        "microstrip_impedance" => json!({"w_mm":1.2,"h_mm":1.6,"eps_r":4.4,"freq_ghz":2.4}),
        "microstrip_width" => json!({"z0_target":50,"h_mm":1.6,"eps_r":4.4}),
        "impedance_matching" => json!({"z_load":{"real":30,"imag":15},"freq_ghz":2.4}),
        "free_space_path_loss" => json!({"freq_ghz":2.4,"distance_m":100}),
        "link_budget" => {
            json!({"tx_power_dbm":20,"tx_gain_dbi":6,"rx_gain_dbi":6,"freq_ghz":5.8,"distance_m":100})
        }
        "noise_figure_cascade" => {
            json!({"stages":[{"name":"LNA","gain_db":15,"nf_db":1.2},{"name":"Mixer","gain_db":-6,"nf_db":8}]})
        }
        "filter_synthesis" => {
            json!({"filter_type":"lowpass","response":"butterworth","order":3,"freq_ghz":2.4})
        }
        "wavelength_freq" => json!({"freq_ghz":60}),
        "skin_depth" => json!({"freq_ghz":1}),
        "radar_range" => json!({"pt_w":1000,"gt_dbi":30,"gr_dbi":30,"freq_ghz":10,"rcs_m2":1}),
        "vswr_return_loss" => json!({"vswr":2}),
        "dbm_watts" => json!({"dbm":20}),
        "thermal_noise" => json!({"bw_hz":1000000}),
        "array_factor" => {
            json!({"n_elements":8,"spacing_wl":0.5,"theta_steer_deg":0,"theta_scan_deg":20})
        }
        "beam_pattern_cut" => json!({"n_elements":8,"spacing_wl":0.5,"theta_steer_deg":0}),
        "shannon_capacity" => json!({"bandwidth_hz":20000000,"snr_db":10}),
        "doppler_shift" => json!({"freq_ghz":10,"velocity_mps":30}),
        "ris_phase_profile" => {
            json!({"n_rows":8,"n_cols":8,"spacing_wl":0.5,"theta_in_deg":0,"phi_in_deg":0,"theta_out_deg":30,"phi_out_deg":0})
        }
        "itu_indoor_path_loss" => json!({"freq_ghz":2.4,"distance_m":10}),
        "two_ray_path_loss" => json!({"freq_ghz":2.4,"distance_m":100,"ht_m":2,"hr_m":1.5}),
        "thermal_noise_sensitivity" => json!({"bandwidth_hz":1000000,"nf_db":5,"snr_min_db":10}),
        "fmcw_range_resolution" => json!({"bandwidth_ghz":1}),
        "fmcw_velocity_resolution" => {
            json!({"center_freq_ghz":77,"chirp_duration_us":100,"n_chirps":128})
        }
        "friis_transmission" => {
            json!({"tx_power_dbm":20,"gt_dbi":6,"gr_dbi":6,"freq_ghz":2.4,"distance_m":100})
        }
        "ris_element_gain" => json!({"n_rows":16,"n_cols":16}),
        _ => json!({}),
    }
}
/// The 27 original calculators in their original order.
pub fn calculators() -> &'static [Calculator] {
    static CATALOG: OnceLock<Vec<Calculator>> = OnceLock::new();
    CATALOG.get_or_init(|| {
        SIGNATURES
            .iter()
            .map(|&(id, desc, args)| {
                let fields = args
                    .iter()
                    .map(|&(key, arg)| {
                        let mut f = property(key);
                        match arg {
                            Arg::Required => f.required = true,
                            Arg::Optional => {}
                            Arg::Number(x) => f.default = Some(json!(x)),
                            Arg::Integer(x) => f.default = Some(json!(x)),
                            Arg::Text(t) => f.default = Some(json!(t)),
                        }
                        if id.starts_with("grounded_coplanar") && key.ends_with("_mm") {
                            f.minimum = Some(1e-6);
                            f.maximum = Some(1000.);
                        }
                        f
                    })
                    .collect();
                let mut description = desc.to_owned();
                if id == "impedance_matching" {
                    description = "Existing L-network matching approximation; Pi/Tee are not implemented. Reported ideal S11 is an assumption, not a solved network response.".into();
                }
                if id.starts_with("microstrip") {
                    description.push_str(". Existing model assumes copper conductivity and loss tangent 0.02; inverse width uses 1 GHz.");
                }
                Calculator {
                    id,
                    title: titled(id),
                    description,
                    fields,
                    conversions: match id {
                        "wavelength_freq" => &["freq_ghz", "wavelength_mm"],
                        "vswr_return_loss" => &["vswr", "return_loss_db", "gamma"],
                        "dbm_watts" => &["dbm", "watts"],
                        _ => &[],
                    },
                    example: example(id),
                }
            })
            .collect()
    })
}
pub fn calculator(id: &str) -> Option<&'static Calculator> {
    calculators().iter().find(|c| c.id == id)
}
fn schema(f: &Field) -> Value {
    let mut s = match f.kind {
        Kind::Number => json!({"type":"number"}),
        Kind::Integer => json!({"type":"integer"}),
        Kind::Choice(values) => json!({"type":"string","enum":values}),
        Kind::Text => json!({"type":"string","maxLength":120}),
        Kind::Impedance => {
            let [re, im] = impedance_fields();
            json!({"type":"object","properties":{"real":schema(&re),"imag":schema(&im)},"required":["real","imag"],"additionalProperties":false})
        }
        Kind::Stages => {
            let [name, gain, nf] = stage_fields();
            json!({"type":"array","minItems":1,"maxItems":32,"items":{"type":"object","properties":{"name":schema(&name),"gain_db":schema(&gain),"nf_db":schema(&nf)},"required":["gain_db","nf_db"],"additionalProperties":false}})
        }
        Kind::Angles => {
            json!({"type":"array","minItems":1,"maxItems":721,"items":{"type":"number","title":"Angle","unit":"deg","minimum":-90,"maximum":90}})
        }
    };
    s["title"] = json!(f.title);
    if !f.unit.is_empty() {
        s["unit"] = json!(f.unit);
    }
    if matches!(f.kind, Kind::Number | Kind::Integer) {
        if let Some(m) = f.minimum {
            s["minimum"] = json!(m);
        }
        if let Some(m) = f.maximum {
            s["maximum"] = json!(m);
        }
        if f.positive {
            s["exclusiveMinimum"] = json!(0);
        }
    }
    if let Some(d) = &f.default {
        s["default"] = d.clone();
    }
    s
}
/// JSON Schema templates equivalent to the original `public_catalog()`.
pub fn definitions() -> Value {
    Value::Array(
        calculators()
            .iter()
            .map(|c| {
                let props: Map<String, Value> =
                    c.fields.iter().map(|f| (f.key.to_owned(), schema(f))).collect();
                let required: Vec<_> = c.fields.iter().filter(|f| f.required).map(|f| f.key).collect();
                let mut parameters = json!({"type":"object","properties":props,"required":required,"additionalProperties":false});
                if !c.conversions.is_empty() {
                    parameters["oneOf"] = json!(c.conversions.iter().map(|k| json!({"required":[k]})).collect::<Vec<_>>());
                }
                json!({"id":c.id,"title":c.title,"description":c.description,"parameters":parameters,"example":c.example})
            })
            .collect(),
    )
}
fn label(f: &Field) -> String {
    if f.unit.is_empty() {
        f.title.clone()
    } else {
        format!("{} ({})", f.title, f.unit)
    }
}
fn plain(v: &Value) -> Option<String> {
    match v {
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(if *b { "yes" } else { "no" }.into()),
        Value::Array(a) if !a.is_empty() && a.iter().all(|x| x.is_string() || x.is_number()) => {
            Some(a.iter().filter_map(plain).collect::<Vec<_>>().join(", "))
        }
        _ => None,
    }
}
/// Initial input text: the original default, else the first listed choice of a
/// required select (the browser default of the original form).
fn display_default(f: &Field) -> String {
    match (&f.default, f.kind) {
        (Some(Value::Array(a)), _) => a.iter().filter_map(plain).collect::<Vec<_>>().join(", "),
        (Some(v), _) => plain(v).unwrap_or_default(),
        (None, Kind::Choice(values)) if f.required => {
            values.first().map(|s| s.to_string()).unwrap_or_default()
        }
        _ => String::new(),
    }
}
fn scalar(f: &Field, text: &str, required: bool, label: &str) -> Result<Option<Value>, String> {
    let raw = text.trim();
    if raw.is_empty() {
        return if required {
            Err(format!("{label} is required."))
        } else {
            Ok(None)
        };
    }
    match f.kind {
        Kind::Choice(values) => {
            if values.contains(&raw) {
                Ok(Some(json!(raw)))
            } else {
                Err(format!("{label}: choose a listed value."))
            }
        }
        Kind::Text => {
            if raw.chars().count() > 120 {
                Err(format!("{label} exceeds 120 characters."))
            } else {
                Ok(Some(json!(raw)))
            }
        }
        _ => {
            let integer = f.kind == Kind::Integer;
            let x = raw
                .parse::<f64>()
                .ok()
                .filter(|x| x.is_finite() && (!integer || x.fract() == 0.))
                .ok_or_else(|| {
                    format!(
                        "{label} must be a finite {}.",
                        if integer { "integer" } else { "number" }
                    )
                })?;
            if let Some(m) = f.minimum.filter(|m| x < *m) {
                return Err(format!("{label} must be at least {m}."));
            }
            if let Some(m) = f.maximum.filter(|m| x > *m) {
                return Err(format!("{label} must be at most {m}."));
            }
            if f.positive && x <= 0. {
                return Err(format!("{label} must be greater than 0."));
            }
            Ok(Some(if integer { json!(x as i64) } else { json!(x) }))
        }
    }
}
fn key(id: &str, field: &str) -> String {
    format!("calc.{id}.{field}")
}
pub fn field_id(key: &str) -> String {
    format!("tools-{}", key.replace('.', "-"))
}
fn stale_id(op: &str) -> String {
    format!("tools-stale-{}", op.replace([':', '_'], "-"))
}
/// `encodeURIComponent` for GET query values.
pub fn encode_component(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.!~*'()".contains(&b) {
            out.push(b as char);
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}
fn query(path: &str, pairs: &[(&str, &str)]) -> String {
    let parts: Vec<_> = pairs
        .iter()
        .filter(|(_, v)| !v.is_empty())
        .map(|(k, v)| format!("{}={}", encode_component(k), encode_component(v)))
        .collect();
    if parts.is_empty() {
        path.into()
    } else {
        format!("{path}?{}", parts.join("&"))
    }
}
fn clip(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

// ---------------------------------------------------------------------------
// State

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Drafts {
    pub fields: BTreeMap<String, String>,
    pub rows: BTreeMap<String, usize>,
    /// Bounded calculator conversation sent as the original `context`.
    pub chat: Vec<Message>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Message {
    pub role: String,
    pub content: String,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Saved {
    schema: String,
    drafts: Drafts,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    pub op: String,
    pub path: String,
    pub body: Option<Value>,
}
#[derive(Clone, Debug, Default)]
pub struct State {
    /// Independent per-page drafts keyed by `data-tools-field`; never credentials.
    pub drafts: Drafts,
    /// Operation → (sequence, request snapshot) while a runtime request is open.
    pub pending: BTreeMap<String, (u64, Value)>,
    pub data: BTreeMap<String, Value>,
    pub sent: BTreeMap<String, Value>,
    pub errors: BTreeMap<String, String>,
    pub notice: Option<String>,
    pub sequence: u64,
    pub restored: bool,
    /// Unreadable saved drafts are kept untouched until explicitly discarded.
    pub storage_blocked: bool,
    pub storage_error: Option<String>,
}
fn allowed_key(key: &str) -> bool {
    key.len() <= 160
        && [
            "gallery.",
            "papers.",
            "term.",
            "translate.",
            "verify.",
            "calc.",
            "touchstone.",
        ]
        .iter()
        .any(|p| key.starts_with(p))
        && key
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'.')
}
fn fits(key: &str, text: &str) -> bool {
    match key {
        "touchstone.content" => text.len() <= MAX_TOUCHSTONE,
        "translate.config" => text.len() <= MAX_CONFIG,
        "calc.chat.query" => text.chars().count() <= MAX_CHAT,
        k if k.ends_with(".angles_deg") => text.len() <= 16 * 1024,
        _ => text.chars().count() <= MAX_TEXT,
    }
}
fn valid(d: &Drafts) -> bool {
    d.fields.len() <= 4096
        && d.fields.iter().all(|(k, v)| allowed_key(k) && fits(k, v))
        && d.rows
            .iter()
            .all(|(k, n)| allowed_key(k) && (1..=32).contains(n))
        && d.chat.len() <= 6
        && d.chat.iter().all(|m| {
            matches!(m.role.as_str(), "user" | "assistant")
                && !m.content.is_empty()
                && m.content.chars().count() <= 1200
        })
}
/// Explicit button → runtime operation. Everything else is local.
pub fn remote_action(action: &str) -> Option<&'static str> {
    Some(match action {
        "tools-capabilities" => "capabilities",
        "tools-gallery-load" => "skills",
        "tools-challenges-load" => "challenges",
        "tools-papers-search" => "papers",
        "tools-term-catalog" => "term-catalog",
        "tools-term-search" => "term-search",
        "tools-term-translate" => "term-translate",
        "tools-term-translate-model" => "term-translate-model",
        "tools-term-verify" => "term-verify",
        "tools-calc-catalog" => "calc-catalog",
        "tools-calc-run" => "calc",
        "tools-calc-interpret" => "calc-chat",
        "tools-touchstone-parse" => "touchstone",
        _ => return None,
    })
}
fn check_catalogue(v: &Value) -> Result<(), String> {
    let defs = v["definitions"].as_array().ok_or(
        "The runtime did not provide its calculator forms; refresh after updating the runtime",
    )?;
    let mut differences = Vec::new();
    for c in calculators() {
        let Some(d) = defs.iter().find(|d| d["id"] == c.id) else {
            differences.push(format!("{} missing", c.id));
            continue;
        };
        let names = |v: &Value| -> BTreeSet<String> {
            v.as_object()
                .map(|o| o.keys().cloned().collect())
                .unwrap_or_default()
        };
        let local: BTreeSet<String> = c.fields.iter().map(|f| f.key.to_owned()).collect();
        if names(&d["parameters"]["properties"]) != local {
            differences.push(format!("{} inputs differ", c.id));
        }
        let required: BTreeSet<&str> = d["parameters"]["required"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        let local_required: BTreeSet<&str> = c
            .fields
            .iter()
            .filter(|f| f.required)
            .map(|f| f.key)
            .collect();
        if required != local_required {
            differences.push(format!("{} required inputs differ", c.id));
        }
    }
    for id in defs.iter().filter_map(|d| d["id"].as_str()) {
        if calculator(id).is_none() {
            differences.push(format!("{id} is not an original calculator"));
        }
    }
    if differences.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "Runtime calculator catalogue differs from the original 27 forms: {}",
            differences.join("; ")
        ))
    }
}
fn accept(op: &str, v: Value) -> Result<Value, String> {
    let ok = match op {
        "capabilities" => v["schema"] == "metaclaw.learning-tools/1",
        "skills" => v["skills"].is_array(),
        "challenges" => v["papers"].is_array() && v["taxonomy"].is_array(),
        "papers" => v["results"].is_array() && v["total_matches"].is_u64(),
        "term-catalog" => v["catalog"]["solvers"].is_array(),
        "term-search" => v["results"].is_array(),
        "term-translate" => {
            v["result"].is_object() && matches!(v["kind"].as_str(), Some("term" | "config"))
        }
        "term-verify" => v["result"]["counts"].is_object() && v["result"]["rows"].is_array(),
        "calc-catalog" => {
            check_catalogue(&v)?;
            true
        }
        "calc-chat" => v["result"].is_object(),
        "touchstone" => {
            network(&v)?;
            true
        }
        op => op
            .strip_prefix("calc:")
            .is_some_and(|id| v["calculator"] == id && v["result"].is_object()),
    };
    if ok {
        Ok(v)
    } else {
        Err(format!(
            "Runtime {op} response shape differs from the original Learning API; nothing was substituted"
        ))
    }
}

impl State {
    pub fn text(&self, key: &str, default: &str) -> String {
        self.drafts
            .fields
            .get(key)
            .cloned()
            .unwrap_or_else(|| default.into())
    }
    fn value(&self, key: &str) -> &str {
        self.drafts
            .fields
            .get(key)
            .map(String::as_str)
            .unwrap_or("")
    }
    pub fn set_field(&mut self, key: &str, text: String) -> Result<(), String> {
        if !allowed_key(key) {
            return Err(format!("Unknown learning tool field {key}"));
        }
        if !fits(key, &text) {
            return Err(if key == "touchstone.content" {
                format!("Touchstone text exceeds {MAX_TOUCHSTONE} bytes, the paired request bound")
            } else {
                "Input exceeds its length bound; the previous draft was kept".into()
            });
        }
        self.drafts.fields.insert(key.into(), text);
        Ok(())
    }
    pub fn selected(&self) -> &'static Calculator {
        calculator(self.value("calc.selected"))
            .or_else(|| calculator("microstrip_impedance"))
            .unwrap_or(&calculators()[0])
    }
    fn rows(&self, key: &str) -> usize {
        self.drafts.rows.get(key).copied().unwrap_or(1).clamp(1, 32)
    }
    fn conversion(&self, c: &Calculator) -> Option<&'static str> {
        let chosen = self.value(&key(c.id, "__input"));
        c.conversions
            .iter()
            .copied()
            .find(|k| *k == chosen)
            .or_else(|| c.conversions.first().copied())
    }
    /// (enabled, required) after the original oneOf/allOf rules.
    pub fn usage(&self, c: &Calculator, f: &Field) -> (bool, bool) {
        if c.conversions.contains(&f.key) {
            let on = self.conversion(c) == Some(f.key);
            return (on, on);
        }
        if c.id == "grounded_coplanar_synthesis" && matches!(f.key, "width_mm" | "gap_mm") {
            // Solving for width holds the gap fixed, and the reverse.
            let gap = self.text(&key(c.id, "solve_for"), "width") == "gap";
            let on = if gap {
                f.key == "width_mm"
            } else {
                f.key == "gap_mm"
            };
            return (on, on);
        }
        if c.id == "filter_synthesis" && f.key == "bw_ghz" {
            let band = matches!(
                self.text(&key(c.id, "filter_type"), "lowpass").as_str(),
                "bandpass" | "bandstop"
            );
            return (true, band);
        }
        (true, f.required)
    }
    fn read(&self, c: &Calculator, f: &Field, required: bool) -> Result<Option<Value>, String> {
        let k = key(c.id, f.key);
        let name = label(f);
        match f.kind {
            Kind::Impedance => {
                let mut o = Map::new();
                for sub in impedance_fields() {
                    let text = self.text(&format!("{k}.{}", sub.key), "");
                    if let Some(v) =
                        scalar(&sub, &text, true, &format!("{} {}", f.title, label(&sub)))?
                    {
                        o.insert(sub.key.into(), v);
                    }
                }
                Ok(Some(Value::Object(o)))
            }
            Kind::Stages => {
                let mut rows = Vec::new();
                for i in 0..self.rows(&k) {
                    let mut o = Map::new();
                    for sub in stage_fields() {
                        let text =
                            self.text(&format!("{k}.{i}.{}", sub.key), &display_default(&sub));
                        let name = format!("Stage {} {}", i + 1, label(&sub).to_lowercase());
                        if let Some(v) = scalar(&sub, &text, sub.required, &name)? {
                            o.insert(sub.key.into(), v);
                        }
                    }
                    rows.push(Value::Object(o));
                }
                Ok(Some(Value::Array(rows)))
            }
            Kind::Angles => {
                let text = self.text(&k, &display_default(f));
                let items: Vec<&str> = text
                    .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
                    .filter(|s| !s.is_empty())
                    .collect();
                if items.is_empty() {
                    return if required {
                        Err(format!("{name}: add at least one value."))
                    } else {
                        Ok(None)
                    };
                }
                if items.len() > 721 {
                    return Err(format!("{name}: at most 721 values."));
                }
                let item = Field {
                    kind: Kind::Number,
                    default: None,
                    ..f.clone()
                };
                let values = items
                    .iter()
                    .enumerate()
                    .map(|(i, s)| {
                        scalar(&item, s, true, &format!("{name} value {}", i + 1))
                            .map(Option::unwrap_or_default)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Some(Value::Array(values)))
            }
            _ => scalar(f, &self.text(&k, &display_default(f)), required, &name),
        }
    }
    /// The original `{calculator, params}` request from the structured form.
    pub fn calculator_request(&self, id: &str) -> Result<Value, String> {
        let c = calculator(id).ok_or("Unknown calculator")?;
        let mut params = Map::new();
        for f in &c.fields {
            let (enabled, required) = self.usage(c, f);
            if enabled && let Some(v) = self.read(c, f, required)? {
                params.insert(f.key.into(), v);
            }
        }
        Ok(json!({"calculator":c.id,"params":params}))
    }
    /// Replace one calculator's drafts with supplied inputs; others revert to defaults.
    pub fn fill(&mut self, id: &str, inputs: &Value) -> Result<(), String> {
        // Model interpretations and saved inputs are untrusted. A rejected
        // adoption must leave every current draft unchanged.
        let mut next = self.clone();
        next.fill_inner(id, inputs)?;
        next.calculator_request(id)?;
        self.drafts = next.drafts;
        Ok(())
    }
    fn fill_inner(&mut self, id: &str, inputs: &Value) -> Result<(), String> {
        let c = calculator(id).ok_or("Unknown calculator")?;
        let inputs = inputs
            .as_object()
            .ok_or("Calculator inputs must be a mapping")?;
        let prefix = format!("calc.{id}.");
        self.drafts.fields.retain(|k, _| !k.starts_with(&prefix));
        self.drafts.rows.retain(|k, _| !k.starts_with(&prefix));
        for (name, v) in inputs {
            let f = c
                .fields
                .iter()
                .find(|f| f.key == name)
                .ok_or_else(|| format!("Input {name} is not part of {}", c.title))?;
            let k = key(id, f.key);
            match f.kind {
                Kind::Impedance => {
                    for sub in ["real", "imag"] {
                        if let Some(t) = plain(&v[sub]) {
                            self.drafts.fields.insert(format!("{k}.{sub}"), t);
                        }
                    }
                }
                Kind::Stages => {
                    let rows = v.as_array().ok_or("Stages must be a list")?;
                    if !(1..=32).contains(&rows.len()) {
                        return Err("Stages must contain 1–32 rows".into());
                    }
                    self.drafts.rows.insert(k.clone(), rows.len());
                    for (i, row) in rows.iter().enumerate() {
                        for sub in ["name", "gain_db", "nf_db"] {
                            if let Some(t) = plain(&row[sub]) {
                                self.drafts.fields.insert(format!("{k}.{i}.{sub}"), t);
                            }
                        }
                    }
                }
                _ => {
                    if let Some(t) = plain(v) {
                        self.drafts.fields.insert(k, t);
                    }
                }
            }
            if c.conversions.contains(&f.key) {
                self.drafts.fields.insert(key(id, "__input"), f.key.into());
            }
        }
        if c.conversions
            .iter()
            .filter(|k| inputs.contains_key(**k))
            .count()
            > 1
        {
            return Err("Provide exactly one conversion input".into());
        }
        self.drafts.fields.insert("calc.selected".into(), id.into());
        Ok(())
    }
    /// Local edits from buttons. Returns false when the action is not local.
    pub fn local(&mut self, action: &str, arg: &str) -> Result<bool, String> {
        let id = self.selected().id;
        let stages = key(id, "stages");
        match action {
            "tools-calc-pick" => {
                calculator(arg).ok_or("Unknown calculator")?;
                self.drafts
                    .fields
                    .insert("calc.selected".into(), arg.into());
            }
            "tools-calc-example" => {
                let c = self.selected();
                self.fill(c.id, &c.example)?;
            }
            "tools-calc-reset" => {
                let prefix = format!("calc.{id}.");
                self.drafts.fields.retain(|k, _| !k.starts_with(&prefix));
                self.drafts.rows.retain(|k, _| !k.starts_with(&prefix));
            }
            "tools-calc-stage-add" => {
                let n = self.rows(&stages);
                if n >= 32 {
                    return Err("The original cascade accepts at most 32 stages".into());
                }
                self.drafts.rows.insert(stages, n + 1);
            }
            "tools-calc-stage-remove" => {
                let n = self.rows(&stages);
                let index = arg
                    .parse::<usize>()
                    .ok()
                    .filter(|i| *i < n)
                    .ok_or("Unknown stage row")?;
                if n <= 1 {
                    return Err("At least one stage is required".into());
                }
                for i in index..n {
                    for sub in ["name", "gain_db", "nf_db"] {
                        let next = self
                            .drafts
                            .fields
                            .remove(&format!("{stages}.{}.{sub}", i + 1));
                        let here = format!("{stages}.{i}.{sub}");
                        match next {
                            Some(t) if i + 1 < n => self.drafts.fields.insert(here, t),
                            _ => self.drafts.fields.remove(&here),
                        };
                    }
                }
                self.drafts.rows.insert(stages, n - 1);
            }
            "tools-calc-adopt" => {
                let r = &self
                    .data
                    .get("calc-chat")
                    .ok_or("Interpret a request first")?["result"];
                let id = r["calculator"]
                    .as_str()
                    .ok_or("The interpretation did not name a calculator")?
                    .to_owned();
                let inputs = [
                    &r["submitted_inputs"],
                    &r["interpretation"]["inputs"],
                    &r["provided_inputs"],
                ]
                .into_iter()
                .find(|v| v.is_object())
                .cloned()
                .ok_or("The interpretation has no inputs to copy")?;
                self.fill(&id, &inputs)?;
            }
            "tools-calc-chat-clear" => {
                self.pending.remove("calc-chat");
                self.drafts.chat.clear();
                self.drafts.fields.remove("calc.chat.query");
                self.data.remove("calc-chat");
                self.errors.remove("calc-chat");
            }
            "tools-touchstone-clear" => {
                self.drafts.fields.remove("touchstone.content");
            }
            "tools-gallery-filter-clear" => {
                self.drafts.fields.remove("gallery.filter");
                self.drafts.fields.remove("gallery.implemented");
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
    /// Pending/result key for a runtime operation.
    pub fn op_key(&self, op: &str) -> String {
        match op {
            "calc" => format!("calc:{}", self.selected().id),
            "term-translate-model" => "term-translate".into(),
            op => op.into(),
        }
    }
    /// Build the exact runtime request from drafts, refusing malformed inputs locally.
    pub fn request(&self, op: &str) -> Result<Request, String> {
        let get = |path: String| {
            Ok(Request {
                op: self.op_key(op),
                path,
                body: None,
            })
        };
        let post = |path: &str, body: Value| {
            Ok(Request {
                op: self.op_key(op),
                path: path.into(),
                body: Some(body),
            })
        };
        let trimmed = |k: &str| self.value(k).trim().to_owned();
        match op {
            "capabilities" => get("/api/suite/learning".into()),
            "skills" => get("/api/skills".into()),
            "challenges" => get("/api/challenge-index".into()),
            "term-catalog" => get("/api/terminology/catalog".into()),
            "papers" => {
                let q = trimmed("papers.query");
                let category = trimmed("papers.category");
                let minimum = self.value("papers.min_relevance").to_owned();
                if q.chars().count() > 256 {
                    return Err("Paper query exceeds 256 characters".into());
                }
                if !category.is_empty()
                    && (category.len() > 64
                        || !category.as_bytes()[0].is_ascii_alphanumeric()
                        || !category
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b"_.:-".contains(&b)))
                {
                    return Err("Category contains unsupported characters".into());
                }
                if !["", "high", "medium", "low"].contains(&minimum.as_str()) {
                    return Err("Unknown minimum relevance".into());
                }
                post(
                    "/api/paper-search",
                    json!({"query":q,"category":category,"min_relevance":minimum}),
                )
            }
            "term-search" => {
                let q = trimmed("term.q");
                if q.is_empty() || q.len() > 1024 {
                    return Err("Enter a search term (at most 1024 bytes)".into());
                }
                let limit = self.text("term.limit", "25");
                let limit = limit.trim();
                if !limit.parse::<usize>().is_ok_and(|n| (1..=100).contains(&n)) {
                    return Err("Result limit must be an integer from 1 to 100".into());
                }
                get(query(
                    "/api/terminology/search",
                    &[
                        ("q", &q),
                        ("limit", limit),
                        ("solver", &trimmed("term.solver")),
                    ],
                ))
            }
            "term-translate" | "term-translate-model" => {
                let source = trimmed("translate.source");
                let target = trimmed("translate.target");
                if source.is_empty() || target.is_empty() {
                    return Err("Enter source and target vocabularies, for example canonical and a solver id".into());
                }
                let mut body = json!({"source":source,"target":target,"strict":self.text("translate.strict","true")=="true"});
                for (field, name) in [
                    ("translate.source_version", "source_version"),
                    ("translate.target_version", "target_version"),
                ] {
                    let v = trimmed(field);
                    if !v.is_empty() {
                        body[name] = json!(v);
                    }
                }
                if self.text("translate.mode", "term") == "config" {
                    if op == "term-translate-model" {
                        return Err("Model assistance applies only to an ambiguous single term; configuration translation stays deterministic".into());
                    }
                    let text = self.value("translate.config").trim();
                    if text.is_empty() {
                        return Err("Paste a configuration mapping (YAML or JSON) with flattened dotted keys".into());
                    }
                    let config: Value = serde_yaml_ng::from_str(text)
                        .map_err(|e| format!("Configuration is not a YAML or JSON mapping: {e}"))?;
                    if !config.is_object() {
                        return Err("Configuration must be a mapping of keys to values".into());
                    }
                    body["config"] = config;
                } else {
                    let term = trimmed("translate.term");
                    if term.is_empty() || term.len() > 4096 {
                        return Err("Enter a term to translate (at most 4096 bytes)".into());
                    }
                    body["term"] = json!(term);
                    body["representation"] = json!(self.text("translate.representation", "term"));
                    let mut context = Map::new();
                    for k in ["scope", "physics", "kind"] {
                        let v = trimmed(&format!("translate.{k}"));
                        if !v.is_empty() {
                            context.insert(k.into(), json!(v));
                        }
                    }
                    if !context.is_empty() {
                        body["context"] = Value::Object(context);
                    }
                    if op == "term-translate-model" {
                        body["model_assist"] = json!(true);
                    }
                }
                post("/api/terminology/translate", body)
            }
            "term-verify" => {
                let (source, target) = (trimmed("verify.source"), trimmed("verify.target"));
                if source.is_empty() || target.is_empty() {
                    return Err("Enter source and target vocabularies to verify".into());
                }
                let (sv, tv) = (
                    trimmed("verify.source_version"),
                    trimmed("verify.target_version"),
                );
                get(query(
                    "/api/terminology/verify",
                    &[
                        ("source", &source),
                        ("target", &target),
                        ("source_version", &sv),
                        ("target_version", &tv),
                    ],
                ))
            }
            "calc-catalog" => post("/api/calc", json!({})),
            "calc" => post("/api/calc", self.calculator_request(self.selected().id)?),
            "calc-chat" => {
                let q = trimmed("calc.chat.query");
                if q.is_empty() || q.chars().count() > MAX_CHAT {
                    return Err(format!(
                        "Describe the calculation in 1–{MAX_CHAT} characters, with quantities and units"
                    ));
                }
                post("/api/calc", json!({"query":q,"context":self.drafts.chat}))
            }
            "touchstone" => {
                let content = self.value("touchstone.content");
                if content.trim().is_empty() {
                    return Err(
                        "Paste Touchstone text, for example the contents of an .s1p or .s2p file"
                            .into(),
                    );
                }
                if content.len() > MAX_TOUCHSTONE {
                    return Err(format!("Touchstone text exceeds {MAX_TOUCHSTONE} bytes"));
                }
                post("/api/touchstone", json!({"content":content}))
            }
            _ => Err(format!("Unknown learning tool request {op}")),
        }
    }
    /// Mark an operation busy before launch; returns the sequence to complete it.
    pub fn begin(&mut self, request: &Request) -> u64 {
        self.sequence += 1;
        let snapshot = request.body.clone().unwrap_or_else(|| json!(request.path));
        self.pending
            .insert(request.op.clone(), (self.sequence, snapshot));
        self.errors.remove(&request.op);
        self.sequence
    }
    pub fn busy(&self, op: &str) -> bool {
        self.pending.contains_key(op)
    }
    /// Apply one response. Superseded responses are ignored (returns false).
    pub fn complete(&mut self, op: &str, sequence: u64, outcome: Result<Value, String>) -> bool {
        if self.pending.get(op).is_none_or(|(s, _)| *s != sequence) {
            return false;
        }
        let Some((_, sent)) = self.pending.remove(op) else {
            return false;
        };
        match outcome.and_then(|v| accept(op, v)) {
            Ok(v) => {
                if op == "calc-chat" {
                    self.converse(&sent, &v);
                }
                self.sent.insert(op.into(), sent);
                self.data.insert(op.into(), v);
                self.errors.remove(op);
            }
            Err(e) => {
                self.errors.insert(op.into(), e);
            }
        }
        true
    }
    /// Original chat context: needs_input turns are kept (≤ 6, ≤ 2000 characters).
    fn converse(&mut self, sent: &Value, v: &Value) {
        let r = &v["result"];
        if r["status"] != "needs_input" {
            self.drafts.chat.clear();
            return;
        }
        let user = clip(sent["query"].as_str().unwrap_or(""), 1000);
        let reply = clip(
            r["message"]
                .as_str()
                .filter(|s| !s.is_empty())
                .unwrap_or("Provide the missing quantities with their units."),
            1000,
        );
        if !user.is_empty() {
            self.drafts.chat.push(Message {
                role: "user".into(),
                content: user,
            });
        }
        self.drafts.chat.push(Message {
            role: "assistant".into(),
            content: reply,
        });
        let skip = self.drafts.chat.len().saturating_sub(6);
        self.drafts.chat.drain(..skip);
        while self
            .drafts
            .chat
            .iter()
            .map(|m| m.content.chars().count())
            .sum::<usize>()
            > 2000
        {
            self.drafts.chat.remove(0);
        }
    }
    /// Whether the shown result no longer matches the current inputs.
    pub fn stale(&self, op: &str, action: &str) -> bool {
        let Some(sent) = self.sent.get(op) else {
            return false;
        };
        match self.request(action) {
            Ok(r) => r.op != op || *sent != r.body.unwrap_or_else(|| json!(r.path)),
            Err(_) => true,
        }
    }
    /// Stale-note element ids for the page, for in-place updates while typing.
    pub fn live(&self, page: &str) -> Vec<(String, bool)> {
        let calc = self.op_key("calc");
        let ops: Vec<(&str, &str)> = match page.strip_prefix("tools-").unwrap_or(page) {
            "challenges" => vec![("papers", "papers")],
            "terminology" => vec![
                ("term-search", "term-search"),
                ("term-translate", "term-translate"),
                ("term-verify", "term-verify"),
            ],
            "calculators" => vec![(calc.as_str(), "calc")],
            "touchstone" => vec![("touchstone", "touchstone")],
            _ => vec![],
        };
        ops.into_iter()
            .filter(|(op, _)| self.data.contains_key(*op))
            .map(|(op, action)| (stale_id(op), self.stale(op, action)))
            .collect()
    }
    /// Draft document for transactional browser storage; large networks stay in the tab.
    pub fn saved(&self) -> Result<String, String> {
        let mut drafts = self.drafts.clone();
        if drafts
            .fields
            .get("touchstone.content")
            .is_some_and(|t| t.len() > MAX_SAVED_TOUCHSTONE)
        {
            drafts.fields.remove("touchstone.content");
        }
        if !valid(&drafts) {
            return Err("Learning drafts exceed their saved schema bounds".into());
        }
        serde_json::to_string(&Saved {
            schema: STORAGE_KEY.into(),
            drafts,
        })
        .map_err(|_| "Cannot serialize learning-tool drafts".into())
    }
    /// Merge saved drafts under current edits. Malformed saves block overwrite.
    pub fn restore(&mut self, saved: Option<&str>) -> Result<(), String> {
        self.restored = true;
        let Some(text) = saved else { return Ok(()) };
        let parsed = match serde_json::from_str::<Saved>(text) {
            Ok(s) if s.schema == STORAGE_KEY && valid(&s.drafts) => s,
            _ => {
                self.storage_blocked = true;
                return Err("Saved learning-tool drafts are unreadable and were kept unchanged. Discard them to save new drafts.".into());
            }
        };
        for (k, v) in parsed.drafts.fields {
            self.drafts.fields.entry(k).or_insert(v);
        }
        for (k, v) in parsed.drafts.rows {
            self.drafts.rows.entry(k).or_insert(v);
        }
        if self.drafts.chat.is_empty() {
            self.drafts.chat = parsed.drafts.chat;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Touchstone network from the runtime parser

#[derive(Clone, Debug, PartialEq)]
pub struct Trace {
    pub name: String,
    pub real: Vec<f64>,
    pub imag: Vec<f64>,
    pub db: Vec<f64>,
    pub phase: Vec<f64>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Network {
    pub ports: usize,
    pub z0: f64,
    pub format: String,
    pub freq_hz: Option<Vec<f64>>,
    pub freq_ghz: Vec<f64>,
    pub traces: Vec<Trace>,
    pub z_real: Vec<f64>,
    pub z_imag: Vec<f64>,
    pub summary: Value,
}
fn series(r: &Value, key: &str, n: Option<usize>) -> Result<Vec<f64>, String> {
    let a = r[key]
        .as_array()
        .ok_or_else(|| format!("Runtime Touchstone response shape differs: {key} is absent"))?;
    let v = a
        .iter()
        .map(|x| x.as_f64().filter(|x| x.is_finite()))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| format!("Runtime Touchstone {key} contains a non-numeric value"))?;
    if n.is_some_and(|n| n != v.len()) {
        return Err(format!(
            "Runtime Touchstone {key} length differs from the frequency list"
        ));
    }
    Ok(v)
}
/// Validate `/api/touchstone` and keep its values exactly as parsed.
pub fn network(v: &Value) -> Result<Network, String> {
    if v["success"] != true {
        return Err("Runtime did not report a parsed Touchstone network".into());
    }
    let r = &v["result"];
    let ports = match r["n_ports"].as_u64() {
        Some(p @ 1..=2) => p as usize,
        _ => {
            return Err("Runtime Touchstone response shape differs: n_ports must be 1 or 2".into());
        }
    };
    let freq_ghz = series(r, "freq_ghz", None)?;
    if freq_ghz.is_empty() {
        return Err("Runtime Touchstone response has no frequency points".into());
    }
    let n = Some(freq_ghz.len());
    let z0 = r["z0"]
        .as_f64()
        .filter(|z| z.is_finite() && *z > 0.)
        .ok_or("Runtime Touchstone response lacks a positive reference impedance")?;
    let names: &[&str] = if ports == 1 {
        &["S11"]
    } else {
        &["S11", "S21", "S12", "S22"]
    };
    let traces = names
        .iter()
        .map(|name| {
            Ok(Trace {
                name: (*name).into(),
                real: series(r, &format!("{name}_real"), n)?,
                imag: series(r, &format!("{name}_imag"), n)?,
                db: series(r, &format!("{name}_mag_db"), n)?,
                phase: series(r, &format!("{name}_phase_deg"), n)?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let freq_hz = if r.get("freq_hz").is_some() {
        Some(series(r, "freq_hz", n)?)
    } else {
        None
    };
    Ok(Network {
        ports,
        z0,
        format: r["format"].as_str().unwrap_or("").into(),
        freq_hz,
        freq_ghz,
        traces,
        z_real: series(r, "Z11_real", n)?,
        z_imag: series(r, "Z11_imag", n)?,
        summary: r["summary"].clone(),
    })
}
pub fn touchstone_csv(n: &Network) -> String {
    let mut s = String::from("freq_ghz");
    if n.freq_hz.is_some() {
        s.push_str(",freq_hz");
    }
    for t in &n.traces {
        let _ = write!(s, ",{0}_real,{0}_imag,{0}_mag_db,{0}_phase_deg", t.name);
    }
    s.push_str(",Z11_real_ohm,Z11_imag_ohm\n");
    for i in 0..n.freq_ghz.len() {
        let _ = write!(s, "{}", n.freq_ghz[i]);
        if let Some(hz) = &n.freq_hz {
            let _ = write!(s, ",{}", hz[i]);
        }
        for t in &n.traces {
            let _ = write!(s, ",{},{},{},{}", t.real[i], t.imag[i], t.db[i], t.phase[i]);
        }
        let _ = writeln!(s, ",{},{}", n.z_real[i], n.z_imag[i]);
    }
    s
}
const SMITH_CENTER: f64 = 180.;
const SMITH_RADIUS: f64 = 160.;
/// SVG position of a reflection coefficient on the unit Smith chart.
pub fn smith_point(re: f64, im: f64) -> (f64, f64) {
    (
        SMITH_CENTER + SMITH_RADIUS * re,
        SMITH_CENTER - SMITH_RADIUS * im,
    )
}
const COLORS: [&str; 4] = ["#0b6bcb", "#2e7d32", "#6a1b9a", "#b5470b"];
fn smith(n: &Network) -> String {
    let (c, r) = (SMITH_CENTER, SMITH_RADIUS);
    let mut s = String::from(
        "<svg class=\"tools-smith\" viewBox=\"0 0 360 360\" width=\"360\" height=\"360\" role=\"img\" aria-label=\"Smith chart of the parsed reflection coefficients\" data-tools-plot=\"smith\"><defs><clipPath id=\"tools-smith-clip\"><circle cx=\"180\" cy=\"180\" r=\"160\"/></clipPath></defs><g fill=\"none\" stroke=\"#9aa5b1\" stroke-width=\"0.6\" clip-path=\"url(#tools-smith-clip)\"><circle cx=\"180\" cy=\"180\" r=\"160\"/><line x1=\"20\" y1=\"180\" x2=\"340\" y2=\"180\"/>",
    );
    // Chart grid: constant resistance circles and reactance arcs (geometry, not data).
    for g in [0.2, 0.5, 1., 2., 5.] {
        let _ = write!(
            s,
            "<circle cx=\"{}\" cy=\"{c}\" r=\"{}\"/>",
            c + r * g / (1. + g),
            r / (1. + g)
        );
        for sign in [1., -1.] {
            let _ = write!(
                s,
                "<circle cx=\"{}\" cy=\"{}\" r=\"{}\"/>",
                c + r,
                c - sign * r / g,
                r / g
            );
        }
    }
    s.push_str("</g>");
    for (k, t) in n
        .traces
        .iter()
        .enumerate()
        .filter(|(_, t)| t.name == "S11" || t.name == "S22")
    {
        let color = COLORS[k % COLORS.len()];
        let points: Vec<String> = t
            .real
            .iter()
            .zip(&t.imag)
            .map(|(re, im)| {
                let (x, y) = smith_point(*re, *im);
                format!("{x},{y}")
            })
            .collect();
        let _ = write!(
            s,
            "<polyline data-tools-trace=\"{0}\" fill=\"none\" stroke=\"{color}\" stroke-width=\"1.6\" points=\"{1}\"><title>{0}</title></polyline>",
            t.name,
            points.join(" ")
        );
        if t.real.len() <= 401 {
            for i in 0..t.real.len() {
                let (x, y) = smith_point(t.real[i], t.imag[i]);
                let _ = write!(
                    s,
                    "<circle cx=\"{x}\" cy=\"{y}\" r=\"2.4\" fill=\"{color}\"><title>{} GHz · {} = {} {} j{}</title></circle>",
                    n.freq_ghz[i],
                    t.name,
                    t.real[i],
                    if t.imag[i] < 0. { "−" } else { "+" },
                    t.imag[i].abs()
                );
            }
        }
    }
    s.push_str("<text x=\"22\" y=\"176\" font-size=\"10\">0</text><text x=\"184\" y=\"176\" font-size=\"10\">1</text><text x=\"328\" y=\"176\" font-size=\"10\">∞</text></svg>");
    s
}
fn magnitude(n: &Network) -> String {
    let (x0, x1, y0, y1) = (64., 624., 16., 224.);
    let fmin = n.freq_ghz.iter().copied().fold(f64::INFINITY, f64::min);
    let fmax = n.freq_ghz.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let all = n.traces.iter().flat_map(|t| t.db.iter().copied());
    let (mut dmin, mut dmax) = all.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), d| {
        (a.min(d), b.max(d))
    });
    if dmin == dmax {
        dmin -= 1.;
        dmax += 1.;
    }
    let x = |f: f64| {
        if fmax > fmin {
            x0 + (f - fmin) / (fmax - fmin) * (x1 - x0)
        } else {
            (x0 + x1) / 2.
        }
    };
    let y = |d: f64| y1 - (d - dmin) / (dmax - dmin) * (y1 - y0);
    let mut s = format!(
        "<svg class=\"tools-magnitude\" viewBox=\"0 0 640 260\" width=\"640\" height=\"260\" role=\"img\" aria-label=\"Parsed S-parameter magnitude versus frequency\" data-tools-plot=\"magnitude\"><rect x=\"{x0}\" y=\"{y0}\" width=\"{}\" height=\"{}\" fill=\"none\" stroke=\"#9aa5b1\"/>",
        x1 - x0,
        y1 - y0
    );
    if (dmin..=dmax).contains(&-10.) {
        let _ = write!(
            s,
            "<line x1=\"{x0}\" x2=\"{x1}\" y1=\"{0}\" y2=\"{0}\" stroke=\"#c62828\" stroke-dasharray=\"4 3\"><title>−10 dB reference</title></line>",
            y(-10.)
        );
    }
    for (k, t) in n.traces.iter().enumerate() {
        let points: Vec<String> = n
            .freq_ghz
            .iter()
            .zip(&t.db)
            .map(|(f, d)| format!("{},{}", x(*f), y(*d)))
            .collect();
        let _ = write!(
            s,
            "<polyline data-tools-trace=\"{0}\" fill=\"none\" stroke=\"{1}\" stroke-width=\"1.6\" points=\"{2}\"><title>|{0}| dB</title></polyline>",
            t.name,
            COLORS[k % COLORS.len()],
            points.join(" ")
        );
    }
    let _ = write!(
        s,
        "<text x=\"{x0}\" y=\"244\" font-size=\"11\">{fmin} GHz</text><text x=\"{x1}\" y=\"244\" font-size=\"11\" text-anchor=\"end\">{fmax} GHz</text><text x=\"{0}\" y=\"{y0}\" font-size=\"11\" text-anchor=\"end\" dominant-baseline=\"hanging\">{dmax} dB</text><text x=\"{0}\" y=\"{y1}\" font-size=\"11\" text-anchor=\"end\">{dmin} dB</text></svg>",
        x0 - 4.
    );
    s
}

// ---------------------------------------------------------------------------
// Rendering

struct Html<'a> {
    s: &'a State,
    out: String,
    keys: Vec<String>,
}
fn hint(text: &str) -> String {
    if text.is_empty() {
        String::new()
    } else {
        format!("<small>{}</small>", escape(text))
    }
}
impl Html<'_> {
    fn push(&mut self, text: &str) {
        self.out.push_str(text);
    }
    fn open(&mut self, key: &str) -> (String, String) {
        self.keys.push(key.into());
        (field_id(key), escape(key))
    }
    fn input(&mut self, key: &str, label: &str, default: &str, attrs: &str, help: &str) {
        let (id, k) = self.open(key);
        let value = escape(&self.s.text(key, default));
        let _ = write!(
            self.out,
            "<label class=\"tools-field\" for=\"{id}\"><span>{}</span><input id=\"{id}\" data-tools-field=\"{k}\" value=\"{value}\" {attrs}>{}</label>",
            escape(label),
            hint(help)
        );
    }
    fn select(
        &mut self,
        key: &str,
        label: &str,
        options: &[(String, String)],
        default: &str,
        attrs: &str,
        help: &str,
    ) {
        let (id, k) = self.open(key);
        let value = self.s.text(key, default);
        let _ = write!(
            self.out,
            "<label class=\"tools-field\" for=\"{id}\"><span>{}</span><select id=\"{id}\" data-tools-field=\"{k}\" {attrs}>",
            escape(label)
        );
        for (v, l) in options {
            let _ = write!(
                self.out,
                "<option value=\"{}\"{}>{}</option>",
                escape(v),
                if *v == value { " selected" } else { "" },
                escape(l)
            );
        }
        let _ = write!(self.out, "</select>{}</label>", hint(help));
    }
    fn textarea(&mut self, key: &str, label: &str, default: &str, attrs: &str, help: &str) {
        let (id, k) = self.open(key);
        let value = escape(&self.s.text(key, default));
        let _ = write!(
            self.out,
            "<label class=\"tools-field tools-wide\" for=\"{id}\"><span>{}</span><textarea id=\"{id}\" data-tools-field=\"{k}\" {attrs}>{value}</textarea>{}</label>",
            escape(label),
            hint(help)
        );
    }
    fn button(&mut self, action: &str, arg: Option<&str>, label: &str, disabled: bool) {
        let id = match arg {
            Some(a) => format!("{action}-{}", a.replace(['.', '_', ':'], "-")),
            None => action.into(),
        };
        let arg = arg
            .map(|a| format!(" data-tools-arg=\"{}\"", escape(a)))
            .unwrap_or_default();
        let _ = write!(
            self.out,
            "<button type=\"button\" id=\"{}\" data-action=\"{}\"{arg}{}>{}</button>",
            escape(&id),
            escape(action),
            if disabled { " disabled" } else { "" },
            escape(label)
        );
    }
    fn status(&mut self, op: &str) {
        if self.s.busy(op) {
            self.push("<p class=\"tools-busy\" role=\"status\" aria-live=\"polite\">Waiting for the paired runtime…</p>");
        }
        if let Some(e) = self.s.errors.get(op) {
            let _ = write!(
                self.out,
                "<p class=\"tools-error\" role=\"alert\">{}</p>",
                escape(e)
            );
        }
    }
    fn stale(&mut self, op: &str, action: &str, verb: &str) {
        if !self.s.data.contains_key(op) {
            return;
        }
        let hidden = if self.s.stale(op, action) {
            ""
        } else {
            " hidden"
        };
        let _ = write!(
            self.out,
            "<p class=\"tools-stale\" id=\"{}\" data-tools-stale=\"{}\"{hidden}>Inputs changed since this result. Press {} to refresh it.</p>",
            stale_id(op),
            escape(op),
            escape(verb)
        );
    }
}
fn options(values: &[(&str, &str)]) -> Vec<(String, String)> {
    values
        .iter()
        .map(|(v, l)| ((*v).into(), (*l).into()))
        .collect()
}
fn facts(v: &Value, rows: &[(&str, &str)]) -> String {
    let mut s = String::from("<dl class=\"tools-facts\">");
    for (k, label) in rows {
        if let Some(t) = plain(&v[*k]) {
            let _ = write!(s, "<dt>{}</dt><dd>{}</dd>", escape(label), escape(&t));
        }
    }
    s.push_str("</dl>");
    s
}
fn cell(v: &Value, depth: usize) -> String {
    match v {
        Value::Null => "—".into(),
        Value::Number(n) => format!("<data value=\"{0}\">{0}</data>", n),
        Value::Array(a) if a.iter().all(Value::is_number) => {
            let joined = a
                .iter()
                .map(Value::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            if a.len() <= 16 {
                escape(&joined)
            } else {
                format!(
                    "<details><summary>{} values</summary><p class=\"tools-series\">{}</p></details>",
                    a.len(),
                    escape(&joined)
                )
            }
        }
        Value::Array(a) if depth < 4 => {
            let mut s = String::from("<ol>");
            for item in a.iter().take(200) {
                let _ = write!(s, "<li>{}</li>", cell(item, depth + 1));
            }
            if a.len() > 200 {
                let _ = write!(s, "<li>… {} more</li>", a.len() - 200);
            }
            s.push_str("</ol>");
            s
        }
        Value::Object(o) if depth < 4 => {
            let mut s = String::from("<table class=\"tools-values\"><tbody>");
            for (k, v) in o {
                let _ = write!(
                    s,
                    "<tr><th scope=\"row\">{}</th><td>{}</td></tr>",
                    escape(k),
                    cell(v, depth + 1)
                );
            }
            s.push_str("</tbody></table>");
            s
        }
        v => escape(&plain(v).unwrap_or_else(|| v.to_string())),
    }
}
/// Calculator result card; every number is the runtime's exact JSON value.
pub fn result_view(r: &Value) -> String {
    let mut s = String::from("<div class=\"tools-result\" data-tools-result-card>");
    if let Some(e) = r["error"].as_str() {
        let _ = write!(
            s,
            "<p class=\"tools-error\" role=\"alert\">{}</p>",
            escape(e)
        );
    }
    let status = r["status"].as_str().unwrap_or("");
    if matches!(status, "needs_input" | "needs_model" | "error") {
        let _ = write!(
            s,
            "<p class=\"tools-status\" data-tools-status=\"{}\">{}</p>",
            escape(status),
            escape(r["message"].as_str().unwrap_or(status))
        );
        if let Some(q) = r["questions"].as_array().filter(|q| !q.is_empty()) {
            s.push_str("<ul>");
            for q in q.iter().filter_map(Value::as_str) {
                let _ = write!(s, "<li>{}</li>", escape(q));
            }
            s.push_str("</ul>");
        }
        if let Some(m) = plain(&r["missing_inputs"]) {
            let _ = write!(s, "<p>Missing inputs: <code>{}</code></p>", escape(&m));
        }
        if r["provided_inputs"].is_object() {
            let _ = write!(
                s,
                "<p>Recognized inputs</p>{}",
                cell(&r["provided_inputs"], 1)
            );
        }
        if let Some(e) = r["example"].as_str() {
            let _ = write!(s, "<p>Example: <code>{}</code></p>", escape(e));
        }
        s.push_str("</div>");
        return s;
    }
    let skip = [
        "submitted_inputs",
        "defaulted_inputs",
        "interpretation",
        "status",
        "calculator",
        "error",
    ];
    s.push_str("<table class=\"tools-values\"><tbody>");
    for (k, v) in r
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(k, _)| !skip.contains(&k.as_str()))
    {
        let _ = write!(
            s,
            "<tr><th scope=\"row\">{}</th><td>{}</td></tr>",
            escape(k),
            cell(v, 1)
        );
    }
    s.push_str("</tbody></table>");
    if r["submitted_inputs"].is_object() {
        let _ = write!(
            s,
            "<h4>Submitted inputs</h4>{}",
            cell(&r["submitted_inputs"], 1)
        );
    }
    if let Some(d) = plain(&r["defaulted_inputs"]) {
        let _ = write!(
            s,
            "<p>Original defaults applied: <code>{}</code></p>",
            escape(&d)
        );
    }
    if r["interpretation"]["mode"] == "lm" {
        s.push_str("<p>Inputs were interpreted by the runtime's configured model and then validated; the reviewed equations computed the values.</p>");
    }
    s.push_str("<p class=\"tools-note\">Analytical approximation from the original equations; not a solver run or material validation.</p></div>");
    s
}
fn nav(h: &mut Html, page: &str) {
    h.push("<nav class=\"pane-tabs\" aria-label=\"Learning tools\">");
    for (id, _, label) in PAGES {
        let name = id.trim_start_matches("tools-");
        let _ = write!(
            h.out,
            "<button type=\"button\" id=\"tools-page-{name}\" data-action=\"tools-page-{name}\" aria-pressed=\"{}\">{}</button>",
            id == page,
            escape(label)
        );
    }
    h.push("</nav>");
}
fn runtime(h: &mut Html) {
    h.push("<section class=\"tools-runtime\" aria-label=\"Paired runtime\">");
    h.button(
        "tools-capabilities",
        None,
        "Check paired runtime",
        h.s.busy("capabilities"),
    );
    h.status("capabilities");
    if let Some(v) = h.s.data.get("capabilities") {
        let text = facts(
            v,
            &[
                ("skills", "Skill records"),
                ("papers", "Papers"),
                ("calculators", "Calculators"),
                ("local_paper_files_configured", "Local PDF library"),
                ("solver_execution", "Solver execution"),
                ("model_inference", "Model inference"),
            ],
        );
        h.push(&text);
    } else {
        h.push("<p>The site is public; actions run on your paired local MetaClaw runtime only when you press a button.</p>");
    }
    h.push("</section>");
}
fn gallery(h: &mut Html) {
    h.push("<section class=\"tools-panel\"><h2>Skill gallery</h2><p>Original extracted skill records packaged with the paired runtime. Loading reads the catalogue; it runs nothing.</p>");
    let loaded = h.s.data.contains_key("skills");
    h.button(
        "tools-gallery-load",
        None,
        if loaded {
            "Reload skill gallery"
        } else {
            "Load skill gallery"
        },
        h.s.busy("skills"),
    );
    h.status("skills");
    let Some(v) = h.s.data.get("skills") else {
        h.push("<p class=\"tools-empty\">Not loaded.</p></section>");
        return;
    };
    h.input(
        "gallery.filter",
        "Filter",
        "",
        "type=\"search\" autocomplete=\"off\" placeholder=\"name, tag, physics domain…\"",
        "",
    );
    h.select(
        "gallery.implemented",
        "Implementation",
        &options(&[
            ("", "All records"),
            ("yes", "Implemented"),
            ("no", "Not implemented"),
        ]),
        "",
        "",
        "",
    );
    h.button("tools-gallery-filter-clear", None, "Clear filter", false);
    let filter = h.s.value("gallery.filter").trim().to_lowercase();
    let implemented = h.s.value("gallery.implemented");
    let skills = v["skills"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    let shown: Vec<&Value> = skills
        .iter()
        .filter(|s| match implemented {
            "yes" => s["implemented"] == true,
            "no" => s["implemented"] != true,
            _ => true,
        })
        .filter(|s| {
            filter.is_empty()
                || [
                    "label",
                    "name",
                    "key",
                    "skill_key",
                    "description",
                    "physics_domain",
                    "engine",
                    "maturity",
                    "task_type",
                    "modality",
                    "model_family",
                    "tags",
                ]
                .iter()
                .filter_map(|k| plain(&s[*k]))
                .any(|t| t.to_lowercase().contains(&filter))
        })
        .collect();
    let _ = write!(
        h.out,
        "<p>{} of {} skill records shown.</p><div class=\"tools-cards\">",
        shown.len(),
        skills.len()
    );
    for s in shown {
        let title = ["label", "name", "key"]
            .iter()
            .find_map(|k| plain(&s[*k]))
            .unwrap_or_else(|| "Untitled skill".into());
        let _ = write!(
            h.out,
            "<article class=\"tools-card\" data-tools-skill=\"{}\"><h3>{}</h3><p><code>{}</code></p><p>{}</p>",
            escape(&plain(&s["skill_key"]).unwrap_or_default()),
            escape(&title),
            escape(&plain(&s["key"]).unwrap_or_default()),
            escape(s["description"].as_str().unwrap_or(""))
        );
        let text = facts(
            s,
            &[
                ("physics_domain", "Physics domain"),
                ("task_type", "Task"),
                ("modality", "Modality"),
                ("model_family", "Model family"),
                ("engine", "Engine"),
                ("maturity", "Maturity"),
                ("freq_ghz", "Center frequency (GHz)"),
                ("implemented", "Implemented"),
                ("ui_enabled", "UI enabled"),
                ("fabricated", "Fabricated"),
                ("measured", "Measured"),
                ("paper_source", "Paper source"),
                ("tags", "Tags"),
                ("filename", "Record"),
            ],
        );
        h.push(&text);
        h.push("</article>");
    }
    h.push("</div></section>");
}
fn challenges(h: &mut Html) {
    h.push("<section class=\"tools-panel\"><h2>Challenge index</h2><p>The original challenge taxonomy and paper metadata packaged with the runtime.</p>");
    h.button(
        "tools-challenges-load",
        None,
        "Load challenge index",
        h.s.busy("challenges"),
    );
    h.status("challenges");
    let mut categories = Vec::new();
    if let Some(v) = h.s.data.get("challenges") {
        let _ = write!(
            h.out,
            "<p>{} papers indexed · source <code>{}</code></p><div class=\"tools-cards\">",
            escape(&plain(&v["total_papers"]).unwrap_or_else(|| "0".into())),
            escape(&plain(&v["source"]).unwrap_or_default())
        );
        for t in v["taxonomy"].as_array().into_iter().flatten() {
            let id = plain(&t["id"]).unwrap_or_default();
            categories.push(id.clone());
            let _ = write!(
                h.out,
                "<article class=\"tools-card\" data-tools-category=\"{}\"><h3>{}</h3><p><code>{}</code></p><p>{}</p>",
                escape(&id),
                escape(&plain(&t["label"]).unwrap_or_else(|| id.clone())),
                escape(&id),
                escape(t["description"].as_str().unwrap_or(""))
            );
            for (k, v) in t
                .as_object()
                .into_iter()
                .flatten()
                .filter(|(k, _)| !["id", "label", "description"].contains(&k.as_str()))
            {
                if let Some(text) = plain(v) {
                    let _ = write!(
                        h.out,
                        "<p><strong>{}</strong>: {}</p>",
                        escape(&titled(k)),
                        escape(&text)
                    );
                }
            }
            h.push("</article>");
        }
        h.push("</div>");
    }
    h.push("</section><section class=\"tools-panel\"><h2>Paper search</h2><p>Searches the packaged paper metadata. Matches are not verified scientific claims.</p><div class=\"tools-form\">");
    h.input(
        "papers.query",
        "Query",
        "",
        "type=\"search\" maxlength=\"256\" list=\"tools-category-list\" autocomplete=\"off\"",
        "Words match title, venue, authors and summaries.",
    );
    h.input(
        "papers.category",
        "Category",
        "",
        "maxlength=\"64\" list=\"tools-category-list\" autocomplete=\"off\"",
        "Optional taxonomy id.",
    );
    h.select(
        "papers.min_relevance",
        "Minimum MetaClaw relevance",
        &options(&[
            ("", "Any"),
            ("high", "High"),
            ("medium", "Medium"),
            ("low", "Low"),
        ]),
        "",
        "",
        "",
    );
    h.push("</div><datalist id=\"tools-category-list\">");
    for c in &categories {
        let _ = write!(h.out, "<option value=\"{}\"></option>", escape(c));
    }
    h.push("</datalist>");
    h.button(
        "tools-papers-search",
        None,
        "Search papers",
        h.s.busy("papers"),
    );
    h.status("papers");
    h.stale("papers", "papers", "Search papers");
    if let Some(v) = h.s.data.get("papers") {
        let _ = write!(
            h.out,
            "<p>{} matching papers (top 20 shown).</p>",
            escape(&plain(&v["total_matches"]).unwrap_or_default())
        );
        if v["category_breakdown"].is_object() {
            h.push(&format!(
                "<details><summary>Category breakdown</summary>{}</details>",
                cell(&v["category_breakdown"], 1)
            ));
        }
        h.push("<div class=\"tools-cards\">");
        for p in v["results"].as_array().into_iter().flatten() {
            let _ = write!(
                h.out,
                "<article class=\"tools-card\"><h3>{}</h3>",
                escape(&plain(&p["title"]).unwrap_or_else(|| "Untitled paper".into()))
            );
            let text = facts(
                p,
                &[
                    ("conf", "Venue"),
                    ("year", "Year"),
                    ("category", "Category"),
                    ("metaclaw_relevance", "MetaClaw relevance"),
                    ("score", "Score"),
                    ("word_hits", "Matched words"),
                    ("challenge_summary", "Challenge"),
                    ("metaclaw_better_summary", "MetaClaw approach"),
                    ("metaclaw_tool", "MetaClaw tool"),
                ],
            );
            h.push(&text);
            h.push("</article>");
        }
        h.push("</div>");
    }
    h.push("</section>");
}
fn concepts(out: &mut String, nodes: &Value, depth: usize, budget: &mut usize) {
    let Some(nodes) = nodes.as_array().filter(|n| !n.is_empty() && depth < 10) else {
        return;
    };
    out.push_str("<ul>");
    for n in nodes {
        if *budget == 0 {
            out.push_str("<li>…</li>");
            break;
        }
        *budget -= 1;
        let id = plain(&n["id"]).unwrap_or_default();
        let _ = write!(
            out,
            "<li><strong>{}</strong> <code>{}</code>{}",
            escape(&plain(&n["label"]).unwrap_or_else(|| id.clone())),
            escape(&id),
            plain(&n["kind"])
                .map(|k| format!(" · {}", escape(&k)))
                .unwrap_or_default()
        );
        concepts(out, &n["children"], depth + 1, budget);
        out.push_str("</li>");
    }
    out.push_str("</ul>");
}
fn table(rows: &[Value], columns: &[(&str, &str)], limit: usize) -> String {
    let mut s = String::from("<table class=\"tools-table\"><thead><tr>");
    for (_, label) in columns {
        let _ = write!(s, "<th scope=\"col\">{}</th>", escape(label));
    }
    s.push_str("</tr></thead><tbody>");
    for r in rows.iter().take(limit) {
        s.push_str("<tr>");
        for (k, _) in columns {
            let _ = write!(s, "<td>{}</td>", cell(&r[*k], 2));
        }
        s.push_str("</tr>");
    }
    s.push_str("</tbody></table>");
    if rows.len() > limit {
        let _ = write!(s, "<p>{} more rows not shown.</p>", rows.len() - limit);
    }
    s
}
fn terminology(h: &mut Html) {
    h.push("<section class=\"tools-panel\"><h2>Terminology catalog</h2><p>Reviewed vocabulary mappings between solver terms and canonical concepts. Mappings describe terminology only; they never imply that a solver is available or was run.</p>");
    h.button(
        "tools-term-catalog",
        None,
        "Load terminology catalog",
        h.s.busy("term-catalog"),
    );
    h.status("term-catalog");
    let mut solvers = vec!["canonical".to_owned()];
    if let Some(v) = h.s.data.get("term-catalog") {
        let c = &v["catalog"];
        let text = facts(
            c,
            &[
                ("schema_version", "Schema"),
                ("ontology_version", "Ontology"),
                ("canonical_concept_count", "Canonical concepts"),
                ("solver_count", "Solver vocabularies"),
            ],
        );
        h.push(&text);
        h.push("<div class=\"tools-cards\">");
        for s in c["solvers"].as_array().into_iter().flatten() {
            let id = plain(&s["id"]).unwrap_or_default();
            solvers.push(id.clone());
            let _ = write!(
                h.out,
                "<article class=\"tools-card\" data-tools-solver=\"{}\"><h3>{}</h3>",
                escape(&id),
                escape(&plain(&s["name"]).unwrap_or_else(|| id.clone()))
            );
            let text = facts(
                s,
                &[
                    ("id", "Id"),
                    ("vendor", "Vendor"),
                    ("product", "Product"),
                    ("aliases", "Aliases"),
                    ("domains", "Domains"),
                    ("methods", "Methods"),
                    ("native_formats", "Native formats"),
                    ("product_versions", "Product versions"),
                    ("api_versions", "API versions"),
                    ("version_policy", "Version policy"),
                    ("mapping_version", "Mapping version"),
                    ("term_count", "Mapped terms"),
                    ("docs_url", "Documentation"),
                ],
            );
            h.push(&text);
            h.push("</article>");
        }
        h.push("</div><details><summary>Canonical concept hierarchy</summary>");
        let mut budget = 2000;
        concepts(&mut h.out, &c["hierarchy"], 0, &mut budget);
        h.push("</details>");
    }
    h.push("<datalist id=\"tools-solver-list\">");
    for s in &solvers {
        let _ = write!(h.out, "<option value=\"{}\"></option>", escape(s));
    }
    h.push("</datalist></section>");

    h.push("<section class=\"tools-panel\"><h2>Search terms</h2><div class=\"tools-form\">");
    h.input(
        "term.q",
        "Term or concept",
        "",
        "type=\"search\" maxlength=\"1024\" autocomplete=\"off\" required",
        "",
    );
    h.input(
        "term.solver",
        "Vocabulary",
        "",
        "list=\"tools-solver-list\" autocomplete=\"off\"",
        "Optional; canonical or a solver id.",
    );
    h.input(
        "term.limit",
        "Result limit",
        "25",
        "type=\"number\" min=\"1\" max=\"100\" step=\"1\"",
        "",
    );
    h.push("</div>");
    h.button(
        "tools-term-search",
        None,
        "Search terminology",
        h.s.busy("term-search"),
    );
    h.status("term-search");
    h.stale("term-search", "term-search", "Search terminology");
    if let Some(v) = h.s.data.get("term-search") {
        let rows: Vec<Value> = v["results"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|r| {
                let canonical = r["source"] == "canonical";
                json!({"source":r["source"],"term":if canonical {&r["label"]} else {&r["native"]},"path":r["native_path"],"canonical":if canonical {&r["id"]} else {&r["canonical_id"]},"label":if canonical {&r["label"]} else {&r["canonical_label"]},"description":r["description"],"scope":([&r["scope"],&r["physics"],&r["kind"]].iter().filter_map(|v|plain(v)).collect::<Vec<_>>().join(" · "))})
            })
            .collect();
        let _ = write!(h.out, "<p>{} results.</p>", rows.len());
        h.push(&table(
            &rows,
            &[
                ("source", "Vocabulary"),
                ("term", "Term"),
                ("path", "Native path"),
                ("canonical", "Canonical id"),
                ("label", "Canonical label"),
                ("description", "Description"),
                ("scope", "Scope · physics · kind"),
            ],
            100,
        ));
    }
    h.push("</section>");

    h.push("<section class=\"tools-panel\"><h2>Translate</h2><p>Deterministic registry translation of one term or a flattened configuration mapping. Nothing is executed.</p><div class=\"tools-form\">");
    h.select(
        "translate.mode",
        "Translate",
        &options(&[
            ("term", "A single term"),
            ("config", "A configuration mapping"),
        ]),
        "term",
        "",
        "",
    );
    h.input(
        "translate.source",
        "Source vocabulary",
        "",
        "list=\"tools-solver-list\" autocomplete=\"off\" required",
        "",
    );
    h.input(
        "translate.target",
        "Target vocabulary",
        "",
        "list=\"tools-solver-list\" autocomplete=\"off\" required",
        "",
    );
    h.input(
        "translate.source_version",
        "Source product version",
        "",
        "autocomplete=\"off\"",
        "Optional.",
    );
    h.input(
        "translate.target_version",
        "Target product version",
        "",
        "autocomplete=\"off\"",
        "Optional.",
    );
    h.select(
        "translate.strict",
        "Strict",
        &options(&[
            ("true", "Yes — unresolved terms fail"),
            ("false", "No — report unresolved terms"),
        ]),
        "true",
        "",
        "",
    );
    let config = h.s.text("translate.mode", "term") == "config";
    if config {
        h.textarea(
            "translate.config",
            "Configuration (YAML or JSON mapping)",
            "",
            "rows=\"8\" spellcheck=\"false\"",
            "Flattened dotted keys, for example solver.mesh.max_size: 0.5",
        );
    } else {
        h.input(
            "translate.term",
            "Term",
            "",
            "maxlength=\"4096\" autocomplete=\"off\" required",
            "",
        );
        h.select(
            "translate.representation",
            "Representation",
            &options(&[("term", "Term"), ("config", "Configuration path")]),
            "term",
            "",
            "",
        );
        h.input(
            "translate.scope",
            "Context scope",
            "",
            "autocomplete=\"off\"",
            "Optional disambiguation context.",
        );
        h.input(
            "translate.physics",
            "Context physics",
            "",
            "autocomplete=\"off\"",
            "",
        );
        h.input(
            "translate.kind",
            "Context kind",
            "",
            "autocomplete=\"off\"",
            "",
        );
    }
    h.push("</div>");
    let busy = h.s.busy("term-translate");
    h.button("tools-term-translate", None, "Translate", busy);
    let ambiguous =
        h.s.data
            .get("term-translate")
            .is_some_and(|v| v["result"]["status"] == "ambiguous");
    if !config {
        h.button(
            "tools-term-translate-model",
            None,
            "Ask configured model to choose a candidate",
            busy || !ambiguous,
        );
    }
    h.status("term-translate");
    h.stale("term-translate", "term-translate", "Translate");
    if let Some(v) = h.s.data.get("term-translate") {
        let r = &v["result"];
        let _ = write!(
            h.out,
            "<p class=\"tools-status\" data-tools-status=\"{}\">{}</p>",
            escape(
                &plain(&r["status"]).unwrap_or_else(|| if v["success"] == true {
                    "success".into()
                } else {
                    "unresolved".into()
                })
            ),
            if v["success"] == true {
                "Translation succeeded."
            } else {
                "Translation is not fully resolved."
            }
        );
        if v["kind"] == "config" {
            let text = facts(
                r,
                &[
                    ("source", "Source"),
                    ("target", "Target"),
                    ("translated_key_count", "Translated keys"),
                    ("unresolved_count", "Unresolved"),
                    ("path_contract", "Path contract"),
                ],
            );
            h.push(&text);
            h.push(&format!(
                "<h4>Translated configuration</h4>{}",
                cell(&r["config"], 1)
            ));
            let reports: Vec<Value> = r["reports"].as_array().cloned().unwrap_or_default();
            h.push(&table(
                &reports,
                &[
                    ("input", "Input"),
                    ("status", "Status"),
                    ("output", "Output"),
                    ("canonical_id", "Canonical id"),
                    ("losses", "Losses"),
                ],
                500,
            ));
        } else {
            let text = facts(
                r,
                &[
                    ("input", "Input"),
                    ("output", "Output"),
                    ("canonical_id", "Canonical id"),
                    ("representation", "Representation"),
                    ("round_trip_safe", "Round-trip safe"),
                    ("source_mapping_version", "Source mapping"),
                    ("target_mapping_version", "Target mapping"),
                    ("source_product_version", "Source version"),
                    ("target_product_version", "Target version"),
                ],
            );
            h.push(&text);
            for (k, title) in [
                ("candidates", "Candidates"),
                ("alternatives", "Alternatives"),
            ] {
                if let Some(a) = r[k].as_array().filter(|a| !a.is_empty()) {
                    h.push(&format!(
                        "<h4>{title}</h4>{}",
                        table(
                            a,
                            &[
                                ("id", "Id"),
                                ("label", "Label"),
                                ("output", "Output"),
                                ("description", "Description")
                            ],
                            50
                        )
                    ));
                }
            }
        }
        if let Some(a) = r["losses"].as_array().filter(|a| !a.is_empty()) {
            h.push(&format!(
                "<h4>Losses</h4>{}",
                table(
                    a,
                    &[
                        ("code", "Code"),
                        ("severity", "Severity"),
                        ("message", "Message")
                    ],
                    100
                )
            ));
        }
        let text = facts(
            &v["model_assist"],
            &[
                ("requested", "Model assistance requested"),
                ("resolution", "Model resolution"),
                ("authoritative_translation", "Authority"),
            ],
        );
        h.push(&text);
    }
    h.push("</section>");

    h.push("<section class=\"tools-panel\"><h2>Verify vocabulary pair</h2><p>Checks every reviewed source representation translates and round-trips. Verifies terminology only, never solver execution.</p><div class=\"tools-form\">");
    h.input(
        "verify.source",
        "Source vocabulary",
        "",
        "list=\"tools-solver-list\" autocomplete=\"off\" required",
        "",
    );
    h.input(
        "verify.target",
        "Target vocabulary",
        "",
        "list=\"tools-solver-list\" autocomplete=\"off\" required",
        "",
    );
    h.input(
        "verify.source_version",
        "Source product version",
        "",
        "autocomplete=\"off\"",
        "Optional.",
    );
    h.input(
        "verify.target_version",
        "Target product version",
        "",
        "autocomplete=\"off\"",
        "Optional.",
    );
    h.push("</div>");
    h.button(
        "tools-term-verify",
        None,
        "Verify mappings",
        h.s.busy("term-verify"),
    );
    h.status("term-verify");
    h.stale("term-verify", "term-verify", "Verify mappings");
    if let Some(v) = h.s.data.get("term-verify") {
        let r = &v["result"];
        let text = facts(
            r,
            &[
                ("success", "All representations resolved"),
                ("verification_scope", "Scope"),
                ("solver_execution_verified", "Solver execution verified"),
                ("total_source_representations", "Source representations"),
                ("mapped_count", "Mapped"),
                ("coverage_ratio", "Coverage ratio"),
            ],
        );
        h.push(&text);
        let counts = [
            json!({"set":"All","counts":r["counts"]}),
            json!({"set":"Terms","counts":r["representation_counts"]["term"]}),
            json!({"set":"Config paths","counts":r["representation_counts"]["config"]}),
        ];
        let flat: Vec<Value> = counts
            .iter()
            .map(|c| {
                let mut row = c["counts"].clone();
                if !row.is_object() {
                    row = json!({});
                }
                row["set"] = c["set"].clone();
                row
            })
            .collect();
        h.push(&table(
            &flat,
            &[
                ("set", "Set"),
                ("exact", "Exact"),
                ("lossy", "Lossy"),
                ("conditional", "Conditional"),
                ("unmapped", "Unmapped"),
                ("ambiguous", "Ambiguous"),
                ("round_trip_safe", "Round-trip safe"),
            ],
            3,
        ));
        let rows = r["rows"].as_array().map(Vec::as_slice).unwrap_or_default();
        h.push(&format!(
            "<details><summary>{} verification rows</summary>{}</details>",
            rows.len(),
            table(
                rows,
                &[
                    ("canonical_id", "Canonical id"),
                    ("representation", "Representation"),
                    ("source_term", "Source"),
                    ("target_term", "Target"),
                    ("status", "Status"),
                    ("round_trip_safe", "Round-trip safe"),
                    ("backward_status", "Backward")
                ],
                300
            )
        ));
    }
    h.push("</section>");
}
fn calc_field(h: &mut Html, c: &Calculator, f: &Field) {
    let (enabled, required) = h.s.usage(c, f);
    let k = key(c.id, f.key);
    let name = label(f);
    let state = if enabled {
        if required { " required" } else { "" }
    } else {
        " disabled"
    };
    let mut help = if !enabled {
        "Not used with the current selection.".to_owned()
    } else if required {
        "Required.".to_owned()
    } else if let Some(d) = f.default.as_ref().filter(|_| f.kind != Kind::Angles) {
        format!(
            "Optional; original default {}.",
            plain(d).unwrap_or_default()
        )
    } else {
        "Optional.".to_owned()
    };
    for (bound, text) in [(f.minimum, "≥"), (f.maximum, "≤")] {
        if let Some(b) = bound.filter(|_| matches!(f.kind, Kind::Number | Kind::Integer)) {
            let _ = write!(help, " {text} {b}.");
        }
    }
    if f.positive {
        help.push_str(" > 0.");
    }
    match f.kind {
        Kind::Number | Kind::Integer | Kind::Text => {
            let mut attrs = if f.kind == Kind::Text {
                "maxlength=\"120\" autocomplete=\"off\"".to_owned()
            } else {
                format!(
                    "type=\"number\" inputmode=\"decimal\" step=\"{}\"",
                    if f.kind == Kind::Integer { "1" } else { "any" }
                )
            };
            if let Some(m) = f.minimum.filter(|_| f.kind != Kind::Text) {
                let _ = write!(attrs, " min=\"{m}\"");
            }
            if let Some(m) = f.maximum.filter(|_| f.kind != Kind::Text) {
                let _ = write!(attrs, " max=\"{m}\"");
            }
            attrs.push_str(state);
            h.input(&k, &name, &display_default(f), &attrs, &help);
        }
        Kind::Choice(values) => {
            let mut opts = Vec::new();
            if !required && f.default.is_none() {
                opts.push((String::new(), "Choose…".to_owned()));
            }
            opts.extend(values.iter().map(|v| ((*v).to_owned(), (*v).to_owned())));
            h.select(&k, &name, &opts, &display_default(f), state, &help);
        }
        Kind::Impedance => {
            let _ = write!(
                h.out,
                "<fieldset class=\"tools-group\"><legend>{}</legend>",
                escape(&name)
            );
            for sub in impedance_fields() {
                let attrs = format!(
                    "type=\"number\" inputmode=\"decimal\" step=\"any\"{}{state}",
                    if sub.positive { " min=\"0\"" } else { "" }
                );
                h.input(
                    &format!("{k}.{}", sub.key),
                    &label(&sub),
                    "",
                    &attrs,
                    if sub.positive {
                        "Required. > 0."
                    } else {
                        "Required."
                    },
                );
            }
            h.push("</fieldset>");
        }
        Kind::Stages => {
            let n = h.s.rows(&k);
            let _ = write!(
                h.out,
                "<fieldset class=\"tools-group\"><legend>{}</legend>",
                escape(&name)
            );
            for i in 0..n {
                let _ = write!(
                    h.out,
                    "<div class=\"rf-array-row\" data-tools-row=\"{i}\"><span>Stage {}</span>",
                    i + 1
                );
                for sub in stage_fields() {
                    let attrs = match sub.kind {
                        Kind::Text => "maxlength=\"120\" autocomplete=\"off\"".to_owned(),
                        _ => format!(
                            "type=\"number\" inputmode=\"decimal\" step=\"any\" min=\"{}\" max=\"{}\" required",
                            sub.minimum.unwrap_or_default(),
                            sub.maximum.unwrap_or_default()
                        ),
                    };
                    let help = if sub.required {
                        "Required."
                    } else {
                        "Optional; original default Stage."
                    };
                    h.input(
                        &format!("{k}.{i}.{}", sub.key),
                        &label(&sub),
                        &display_default(&sub),
                        &attrs,
                        help,
                    );
                }
                let index = i.to_string();
                h.button(
                    "tools-calc-stage-remove",
                    Some(&index),
                    "Remove stage",
                    n <= 1,
                );
                h.push("</div>");
            }
            h.button("tools-calc-stage-add", None, "Add stage", n >= 32);
            h.push("<small>1–32 stages, cascaded in order.</small></fieldset>");
        }
        Kind::Angles => {
            h.textarea(&k, &name, &display_default(f), &format!("rows=\"3\" spellcheck=\"false\"{state}"), "Comma-separated angles, −90…90 deg, 1–721 values. Leave empty for the original −90…90 sweep.");
        }
    }
}
fn calculators_page(h: &mut Html) {
    let c = h.s.selected();
    h.push("<section class=\"tools-panel\"><h2>RF calculators</h2><p>The 27 original analytical calculators with their original input fields and units. The paired runtime validates the inputs again and evaluates the reviewed equations; no solver runs.</p>");
    let all: Vec<(String, String)> = calculators()
        .iter()
        .map(|c| (c.id.to_owned(), c.title.clone()))
        .collect();
    h.select("calc.selected", "Calculator", &all, c.id, "", "");
    h.push("<details><summary>Browse all 27 calculators</summary><div class=\"tools-cards calc-grid\">");
    for item in calculators() {
        let _ = write!(
            h.out,
            "<article class=\"tools-card calc-card\"><h3>{}</h3><p>{}</p>",
            escape(&item.title),
            escape(&item.description)
        );
        h.button(
            "tools-calc-pick",
            Some(item.id),
            "Open form",
            item.id == c.id,
        );
        h.push("</article>");
    }
    h.push("</div></details>");
    let _ = write!(
        h.out,
        "<article class=\"tools-form-card\" data-tools-calculator=\"{}\"><h3>{}</h3><p>{}</p><div class=\"tools-form\">",
        c.id,
        escape(&c.title),
        escape(&c.description)
    );
    if !c.conversions.is_empty() {
        let opts: Vec<(String, String)> = c
            .conversions
            .iter()
            .filter_map(|k| c.fields.iter().find(|f| f.key == *k))
            .map(|f| (f.key.to_owned(), label(f)))
            .collect();
        let first = c.conversions.first().copied().unwrap_or_default();
        h.select(
            &key(c.id, "__input"),
            "Input to convert",
            &opts,
            first,
            "",
            "Exactly one source quantity is submitted.",
        );
    }
    for f in &c.fields {
        calc_field(h, c, f);
    }
    h.push("</div>");
    let op = h.s.op_key("calc");
    h.button("tools-calc-run", None, "Calculate", h.s.busy(&op));
    h.button("tools-calc-example", None, "Load example", false);
    h.button("tools-calc-reset", None, "Reset to defaults", false);
    h.status(&op);
    h.stale(&op, "calc", "Calculate");
    if let Some(v) = h.s.data.get(&op) {
        h.push(&result_view(&v["result"]));
    }
    let schema = definitions()
        .as_array()
        .and_then(|d| d.iter().find(|d| d["id"] == c.id).cloned())
        .unwrap_or_default();
    let _ = write!(
        h.out,
        "<details class=\"tools-advanced\"><summary>Original input schema</summary><pre>{}</pre></details></article></section>",
        escape(&pretty(&schema))
    );

    h.push("<section class=\"tools-panel\"><h2>Natural-language interpretation (optional)</h2><p>Only when you press Interpret does the paired runtime pass your request to the model configured on that computer; the reviewed equations still compute and invalid model output is refused. Without a configured model the fixed forms above remain the way to calculate.</p>");
    if let Some(lm) = h.s.data.get("calc-catalog").map(|v| &v["lm"]) {
        let _ = write!(
            h.out,
            "<p class=\"tools-status\">{}</p>",
            escape(lm["message"].as_str().or(lm["reason"].as_str()).unwrap_or(
                if lm["configured"] == true {
                    "A model is configured."
                } else {
                    "No model is configured."
                }
            ))
        );
    }
    if !h.s.drafts.chat.is_empty() {
        h.push("<ol class=\"tools-chat\">");
        for m in &h.s.drafts.chat {
            let _ = write!(
                h.out,
                "<li data-role=\"{}\"><strong>{}</strong> {}</li>",
                escape(&m.role),
                if m.role == "user" {
                    "You:"
                } else {
                    "Calculator:"
                },
                escape(&m.content)
            );
        }
        h.push("</ol>");
    }
    h.textarea(
        "calc.chat.query",
        "Request",
        "",
        &format!("rows=\"3\" maxlength=\"{MAX_CHAT}\""),
        "Include quantities and units, for example: GCPW width=1.5mm gap=0.3mm height=1.6mm er=4.4",
    );
    h.button(
        "tools-calc-interpret",
        None,
        "Interpret",
        h.s.busy("calc-chat"),
    );
    h.button("tools-calc-chat-clear", None, "Clear conversation", false);
    h.status("calc-chat");
    if let Some(v) = h.s.data.get("calc-chat") {
        let r = &v["result"];
        h.push(&result_view(r));
        if r["calculator"]
            .as_str()
            .is_some_and(|id| calculator(id).is_some())
            && [
                &r["submitted_inputs"],
                &r["interpretation"]["inputs"],
                &r["provided_inputs"],
            ]
            .iter()
            .any(|v| v.is_object())
        {
            h.button(
                "tools-calc-adopt",
                None,
                "Copy these inputs into the form",
                false,
            );
        }
    }
    h.push("</section><section class=\"tools-panel\"><h2>Runtime calculator catalogue</h2><p>Checks the paired runtime's calculator identifiers, input names and required fields against the 27 forms above.</p>");
    h.button(
        "tools-calc-catalog",
        None,
        "Compare runtime catalogue",
        h.s.busy("calc-catalog"),
    );
    h.status("calc-catalog");
    if h.s.data.contains_key("calc-catalog") {
        h.push(
            "<p>The runtime provides the same 27 identifiers, input names and required fields.</p>",
        );
    }
    h.push("</section>");
}
fn touchstone(h: &mut Html) {
    h.push("<section class=\"tools-panel\"><h2>Touchstone viewer</h2><p>Paste Touchstone text (.s1p or .s2p contents). The paired runtime's parser returns the network and the charts plot exactly those values. No file is read and no solver runs.</p>");
    h.textarea("touchstone.content", "Touchstone text", "", "rows=\"14\" spellcheck=\"false\" autocomplete=\"off\" wrap=\"off\" placeholder=\"! comment&#10;# GHZ S DB R 50&#10;2.40 -8.0 0\"", "");
    let bytes = h.s.value("touchstone.content").len();
    let _ = write!(
        h.out,
        "<p class=\"tools-note\">{bytes} bytes pasted. Text up to {MAX_SAVED_TOUCHSTONE} bytes is kept as a browser draft.</p>"
    );
    h.button(
        "tools-touchstone-parse",
        None,
        "Parse and plot",
        h.s.busy("touchstone"),
    );
    h.button(
        "tools-touchstone-clear",
        None,
        "Clear pasted text",
        bytes == 0,
    );
    h.status("touchstone");
    h.stale("touchstone", "touchstone", "Parse and plot");
    let Some(v) = h.s.data.get("touchstone") else {
        h.push("</section>");
        return;
    };
    let n = match network(v) {
        Ok(n) => n,
        Err(e) => {
            let _ = write!(
                h.out,
                "<p class=\"tools-error\" role=\"alert\">{}</p></section>",
                escape(&e)
            );
            return;
        }
    };
    let _ = write!(
        h.out,
        "<p>{}-port network · {} points · format {} · Z0 {} Ω</p>",
        n.ports,
        n.freq_ghz.len(),
        escape(&n.format),
        n.z0
    );
    let text = facts(
        &n.summary,
        &[
            ("min_S11_db", "Minimum |S11| (dB)"),
            ("max_S11_db", "Maximum |S11| (dB)"),
            ("resonance_freq_ghz", "Frequency of minimum |S11| (GHz)"),
            ("bw_minus10db_ghz", "Span below −10 dB (GHz)"),
            ("freq_range_ghz", "Frequency range (GHz)"),
            ("S21_max_db", "Maximum |S21| (dB)"),
            ("S21_min_db", "Minimum |S21| (dB)"),
        ],
    );
    h.push(&text);
    h.push("<div class=\"tools-plots\">");
    h.push(&smith(&n));
    h.push(&magnitude(&n));
    h.push("</div><p class=\"tools-legend\">");
    for (k, t) in n.traces.iter().enumerate() {
        let _ = write!(
            h.out,
            "<span style=\"color:{}\">■ {}</span> ",
            COLORS[k % COLORS.len()],
            t.name
        );
    }
    h.push("</p>");
    let rows = n.freq_ghz.len();
    let _ = write!(
        h.out,
        "<details{}><summary>Parsed values ({rows} points)</summary><table class=\"tools-table\" data-tools-table=\"touchstone\"><thead><tr><th scope=\"col\">f (GHz)</th>",
        if rows <= 50 { " open" } else { "" }
    );
    for t in &n.traces {
        let _ = write!(
            h.out,
            "<th scope=\"col\">{0} re</th><th scope=\"col\">{0} im</th><th scope=\"col\">|{0}| dB</th><th scope=\"col\">∠{0} deg</th>",
            t.name
        );
    }
    h.push(
        "<th scope=\"col\">Z11 re (Ω)</th><th scope=\"col\">Z11 im (Ω)</th></tr></thead><tbody>",
    );
    for i in 0..rows.min(MAX_TABLE_ROWS) {
        let _ = write!(h.out, "<tr><td>{}</td>", n.freq_ghz[i]);
        for t in &n.traces {
            let _ = write!(
                h.out,
                "<td>{}</td><td>{}</td><td>{}</td><td>{}</td>",
                t.real[i], t.imag[i], t.db[i], t.phase[i]
            );
        }
        let _ = write!(
            h.out,
            "<td>{}</td><td>{}</td></tr>",
            n.z_real[i], n.z_imag[i]
        );
    }
    h.push("</tbody></table>");
    if rows > MAX_TABLE_ROWS {
        let _ = write!(
            h.out,
            "<p>{} more points are in the CSV download.</p>",
            rows - MAX_TABLE_ROWS
        );
    }
    h.push("</details>");
    h.button(
        "tools-touchstone-csv",
        None,
        "Prepare CSV of parsed points",
        false,
    );
    h.push("<div class=\"document\"><div data-tools-export=\"touchstone\"></div></div></section>");
}
fn build<'a>(state: &'a State, page: &str) -> Html<'a> {
    let page = if page.starts_with("tools-") {
        page.to_owned()
    } else {
        format!("tools-{page}")
    };
    let mut h = Html {
        s: state,
        out: String::new(),
        keys: Vec::new(),
    };
    let _ = write!(
        h.out,
        "<section class=\"learning-tools\" data-tools-page=\"{}\"><header><h1>Learning tools</h1><p>Original MetaClaw learning resources and RF calculators.</p></header>",
        escape(&page)
    );
    nav(&mut h, &page);
    runtime(&mut h);
    if let Some(e) = &state.storage_error {
        let _ = write!(
            h.out,
            "<p class=\"tools-error\" role=\"alert\">{}</p>",
            escape(e)
        );
    }
    if state.storage_blocked {
        h.button("tools-storage-discard", None, "Discard saved drafts", false);
    }
    if let Some(n) = &state.notice {
        let _ = write!(
            h.out,
            "<p class=\"tools-error\" role=\"alert\">{}</p>",
            escape(n)
        );
    }
    match page.as_str() {
        "tools-challenges" => challenges(&mut h),
        "tools-terminology" => terminology(&mut h),
        "tools-calculators" => calculators_page(&mut h),
        "tools-touchstone" => touchstone(&mut h),
        _ => gallery(&mut h),
    }
    h.push("</section>");
    h
}
/// Page HTML. `page` is a `PAGES` id (`tools-…`) or its bare name.
pub fn render(state: &State, page: &str) -> String {
    build(state, page).out
}
/// Draft keys rendered on a page, for capturing DOM values before a request.
pub fn field_keys(state: &State, page: &str) -> Vec<String> {
    build(state, page).keys
}
