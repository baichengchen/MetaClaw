//! Rust port of the seven numerical evaluators in
//! `python/metaclaw_core/closed_form/api.py`, with the original strict SI
//! admission, refusal messages, discovery records and
//! `metahz.closed-form-evaluation/v1` result. Pure f64 code: no Python, IO,
//! expressions, solver dispatch or network.
//!
//! Each formula keeps the original operation order. CPython evaluates `x**k` with
//! C `pow`; squares here are the correctly rounded `powi(2)` product and other
//! powers call the platform `pow`. `hypot` and `ln_1p` use the platform libm;
//! CPython's own `math.hypot` can differ by about one ulp when both waveguide
//! indices are nonzero. The original's OverflowError/ZeroDivisionError guard is
//! unreachable inside the admitted ranges (divisors are bounded away from zero,
//! powers are bounded), so only its nonfinite-result refusal is kept. One
//! platform-dependent exception: a libm that reports a subnormal `pow` square
//! (current near 1e-160 A) as ERANGE makes CPython refuse; Rust returns the IEEE value.
use crate::model::Result;
use serde_json::{Map, Number, Value, json};
use std::f64::consts::PI;

pub const SCHEMA: &str = "metahz.closed-form-evaluation/v1";
pub const C0: f64 = 299792458.0;
/// 2022 CODATA epsilon0 as published; uncertainty is not propagated.
pub const EPS0: f64 = 8.8541878188e-12;
pub const MU0: f64 = 1.0 / (EPS0 * C0 * C0);
pub const ETA0: f64 = MU0 * C0;
const EVIDENCE: &str = "Analytic formula evaluation and stated consistency quantities; no native solve or experimental validation";
const UNKNOWN: &str = "Unknown evaluator; call list_evaluators() for the closed supported set";
const NONFINITE: &str = "Parameters produce a nonfinite result";

/// A schema bound, kept as the original Python int or float.
#[derive(Clone, Copy)]
enum Bound {
    I(i64),
    F(f64),
}
impl Bound {
    fn value(self) -> f64 {
        match self {
            Bound::I(v) => v as f64,
            Bound::F(v) => v,
        }
    }
    fn json(self) -> Value {
        match self {
            Bound::I(v) => Value::from(v),
            Bound::F(v) => Value::from(v),
        }
    }
    /// Smallest integer at or above the bound; every bound is within 1e18.
    fn ceil(self) -> i128 {
        match self {
            Bound::I(v) => v.into(),
            Bound::F(v) => v.ceil() as i128,
        }
    }
    fn floor(self) -> i128 {
        match self {
            Bound::I(v) => v.into(),
            Bound::F(v) => v.floor() as i128,
        }
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Number,
    Integer,
    Choice(&'static [&'static str]),
}

#[derive(Clone, Copy)]
struct Parameter {
    name: &'static str,
    unit: &'static str,
    minimum: Bound,
    maximum: Bound,
    default: Option<f64>,
    kind: Kind,
}

const fn number(name: &'static str, unit: &'static str, minimum: Bound, maximum: Bound) -> Parameter {
    Parameter { name, unit, minimum, maximum, default: None, kind: Kind::Number }
}
const fn length(name: &'static str) -> Parameter {
    number(name, "m", Bound::F(1e-12), Bound::F(1e12))
}
const fn frequency(name: &'static str) -> Parameter {
    number(name, "Hz", Bound::F(1e-6), Bound::F(1e18))
}
const fn relative(name: &'static str) -> Parameter {
    Parameter { default: Some(1.0), ..number(name, "1", Bound::F(1e-6), Bound::F(1e6)) }
}
const fn index(name: &'static str) -> Parameter {
    Parameter { kind: Kind::Integer, ..number(name, "1", Bound::I(0), Bound::I(10000)) }
}
const MODE: Parameter =
    Parameter { kind: Kind::Choice(&["TE", "TM"]), ..number("mode", "1", Bound::F(1e-12), Bound::F(1e12)) };

impl Parameter {
    /// `Parameter.read`: exact type, finiteness and inclusive range admission.
    fn read(&self, value: &Value) -> Result<Value> {
        let name = self.name;
        if let Kind::Choice(choices) = self.kind {
            return match value.as_str() {
                Some(text) if choices.contains(&text) => Ok(Value::from(text)),
                _ => Err(format!("{name} must be one of {}", choices.join(", "))),
            };
        }
        let integer = matches!(self.kind, Kind::Integer);
        let kind = if integer { "integer" } else { "number" };
        let refuse = || format!("{name} must be a finite {kind}; booleans and numeric strings reject");
        let Value::Number(number) = value else { return Err(refuse()) };
        let whole = number.as_i64().map(i128::from).or_else(|| number.as_u64().map(i128::from));
        let (admitted, normalized) = match (whole, number.as_f64()) {
            // A JSON integer is a Python int: compare it exactly, then float() rounds.
            (Some(v), _) => (
                self.minimum.ceil() <= v && v <= self.maximum.floor(),
                if integer { Value::from(v as i64) } else { Value::from(v as f64) },
            ),
            (None, Some(x)) if !integer => {
                (x.is_finite() && self.minimum.value() <= x && x <= self.maximum.value(), Value::from(x))
            }
            _ => return Err(refuse()),
        };
        if !admitted {
            return Err(format!(
                "{name} must be finite and within [{}, {}] {}",
                python_g(self.minimum.value()),
                python_g(self.maximum.value()),
                self.unit
            ));
        }
        Ok(normalized)
    }

    fn schema(&self) -> Value {
        let kind = match self.kind {
            Kind::Number => "number",
            Kind::Integer => "integer",
            Kind::Choice(_) => "string",
        };
        let mut schema = json!({"type": kind, "unit": self.unit});
        if let Kind::Choice(choices) = self.kind {
            schema["enum"] = json!(choices);
        } else {
            schema["minimum"] = self.minimum.json();
            schema["maximum"] = self.maximum.json();
        }
        if let Some(default) = self.default {
            schema["default"] = Value::from(default);
        }
        schema
    }
}

/// Python `format(x, "g")`: six significant digits, exponent form outside [1e-4, 1e6).
fn python_g(x: f64) -> String {
    let scientific = format!("{x:.5e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((scientific.as_str(), "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    if (-4..6).contains(&exponent) {
        trim_zeros(&format!("{:.*}", (5 - exponent) as usize, x))
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim_zeros(mantissa), exponent.unsigned_abs())
    }
}
fn trim_zeros(text: &str) -> String {
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        text.to_string()
    }
}

/// One named output or check; complex values are `{real, imag}`.
enum Out {
    Real(f64),
    Complex(f64, f64),
    Text(&'static str),
    Null,
}
use Out::{Complex, Null, Real, Text};

type Inputs = Map<String, Value>;
type Fields = Vec<(&'static str, Out)>;
type Formula = Result<(Fields, Fields)>;

struct Evaluator {
    id: &'static str,
    name: &'static str,
    exactness: &'static str,
    model: &'static str,
    parameters: &'static [Parameter],
    example: fn() -> Value,
    assumptions: &'static [&'static str],
    equations: &'static [&'static str],
    proof: &'static [&'static str],
    extensions: &'static [&'static str],
    references: &'static [&'static str],
    function: fn(&Inputs) -> Formula,
}

/// Admitted inputs are already finite numbers; NaN only marks an internal misuse.
fn get(p: &Inputs, name: &str) -> f64 {
    p.get(name).and_then(Value::as_f64).unwrap_or(f64::NAN)
}

fn coulomb(p: &Inputs) -> Formula {
    let epsilon = EPS0 * get(p, "epsilon_r");
    let radius = get(p, "distance_m");
    let potential = get(p, "charge_c") / (4.0 * PI * epsilon * radius);
    let field = potential / radius;
    Ok((
        vec![("potential_v", Real(potential)), ("field_radial_v_m", Real(field))],
        vec![("enclosed_charge_from_gauss_c", Real(4.0 * PI * radius.powi(2) * epsilon * field))],
    ))
}

fn fresnel(p: &Inputs) -> Formula {
    let (first, second) = (get(p, "eta1_ohm"), get(p, "eta2_ohm"));
    let reflection = (second - first) / (second + first);
    let transmission = 2.0 * second / (second + first);
    let reflectance = reflection.powi(2);
    let transmittance = 4.0 * first * second / (first + second).powi(2);
    Ok((
        vec![
            ("electric_reflection", Real(reflection)),
            ("electric_transmission", Real(transmission)),
            ("power_reflectance", Real(reflectance)),
            ("power_transmittance", Real(transmittance)),
        ],
        vec![
            ("power_sum", Real(reflectance + transmittance)),
            ("tangential_e_residual", Real(1.0 + reflection - transmission)),
            ("tangential_h_residual_per_ohm", Real((1.0 - reflection) / first - transmission / second)),
        ],
    ))
}

fn coax(p: &Inputs) -> Formula {
    let (inner, outer) = (get(p, "inner_radius_m"), get(p, "outer_radius_m"));
    if outer <= inner {
        return Err("outer_radius_m must exceed inner_radius_m".into());
    }
    // log1p retains precision when the conductor separation is small.
    let logarithm = ((outer - inner) / inner).ln_1p();
    let (epsilon, mu) = (EPS0 * get(p, "epsilon_r"), MU0 * get(p, "mu_r"));
    let capacitance = 2.0 * PI * epsilon / logarithm;
    let inductance = mu * logarithm / (2.0 * PI);
    let velocity = C0 / (get(p, "epsilon_r") * get(p, "mu_r")).sqrt();
    Ok((
        vec![
            ("capacitance_f_m", Real(capacitance)),
            ("inductance_h_m", Real(inductance)),
            ("impedance_ohm", Real((inductance / capacitance).sqrt())),
            ("phase_velocity_m_s", Real(velocity)),
        ],
        vec![("lc_velocity_squared", Real(inductance * capacitance * velocity.powi(2)))],
    ))
}

fn waveguide(p: &Inputs) -> Formula {
    let (m, n) = (get(p, "m"), get(p, "n"));
    let te = p.get("mode").and_then(Value::as_str) == Some("TE");
    if (m == 0.0 && n == 0.0) || (!te && (m == 0.0 || n == 0.0)) {
        return Err("TE requires at least one nonzero index; TM requires m and n both positive".into());
    }
    let speed = C0 / (get(p, "epsilon_r") * get(p, "mu_r")).sqrt();
    let kc = PI * (m / get(p, "width_m")).hypot(n / get(p, "height_m"));
    let cutoff = speed * kc / (2.0 * PI);
    let frequency = get(p, "frequency_hz");
    let omega = 2.0 * PI * frequency;
    let (epsilon, mu) = (EPS0 * get(p, "epsilon_r"), MU0 * get(p, "mu_r"));
    let (beta, attenuation, impedance, group_velocity, wavelength, state) = if frequency > cutoff {
        let factor = ((frequency - cutoff) / frequency * (1.0 + cutoff / frequency)).sqrt();
        let beta = omega / speed * factor;
        let real = if te { omega * mu / beta } else { beta / (omega * epsilon) };
        (beta, 0.0, Complex(real, 0.0), Real(speed * factor), Real(2.0 * PI / beta), "propagating")
    } else if frequency < cutoff {
        let attenuation = kc * ((cutoff - frequency) / cutoff * (1.0 + frequency / cutoff)).sqrt();
        let imag = if te { omega * mu / attenuation } else { -attenuation / (omega * epsilon) };
        (0.0, attenuation, Complex(0.0, imag), Null, Null, "evanescent")
    } else {
        // TE impedance diverges at cutoff (null); TM impedance is zero.
        (0.0, 0.0, if te { Null } else { Complex(0.0, 0.0) }, Null, Null, "cutoff")
    };
    let free = (omega / speed).powi(2);
    let residual = (beta.powi(2) - attenuation.powi(2) + kc.powi(2) - free) / kc.powi(2).max(free);
    Ok((
        vec![
            ("cutoff_hz", Real(cutoff)),
            ("state", Text(state)),
            ("beta_rad_m", Real(beta)),
            ("attenuation_np_m", Real(attenuation)),
            ("wave_impedance_ohm", impedance),
            ("group_velocity_m_s", group_velocity),
            ("guide_wavelength_m", wavelength),
        ],
        vec![
            ("dispersion_relative_residual", Real(residual)),
            ("cutoff_impedance_note", Text("TE impedance diverges at cutoff and is represented by null")),
        ],
    ))
}

fn skin(p: &Inputs) -> Formula {
    let omega = 2.0 * PI * get(p, "frequency_hz");
    let (mu, sigma) = (MU0 * get(p, "mu_r"), get(p, "conductivity_s_m"));
    let ratio = sigma / (omega * EPS0 * get(p, "epsilon_r"));
    if ratio < 1000.0 {
        return Err("skin_depth requires sigma/(omega*epsilon) >= 1000 for the admitted MQS reduction".into());
    }
    let depth = (2.0 / (omega * mu * sigma)).sqrt();
    let resistance = 1.0 / (sigma * depth);
    Ok((
        vec![
            ("skin_depth_m", Real(depth)),
            ("surface_impedance_ohm", Complex(resistance, resistance)),
            ("attenuation_np_m", Real(1.0 / depth)),
            ("phase_constant_rad_m", Real(1.0 / depth)),
        ],
        vec![
            ("conduction_to_displacement_ratio", Real(ratio)),
            ("field_ratio_one_skin_depth", Real((-1.0f64).exp())),
            ("surface_power_per_h_peak_squared_w_m2", Real(resistance / 2.0)),
        ],
    ))
}

fn dipole(p: &Inputs) -> Formula {
    let kl = 2.0 * PI * get(p, "frequency_hz") * get(p, "length_m") / C0;
    if kl > 0.1 {
        return Err("hertzian_dipole requires k0*length_m <= 0.1 for the prescribed short-current model".into());
    }
    let resistance = ETA0 * kl.powi(2) / (6.0 * PI);
    let power = get(p, "current_peak_a").powi(2) * resistance / 2.0;
    Ok((
        vec![
            ("radiated_power_w", Real(power)),
            ("radiation_resistance_ohm", Real(resistance)),
            ("directivity", Real(1.5)),
            ("maximum_radiation_intensity_w_sr", Real(power * 3.0 / (8.0 * PI))),
        ],
        vec![("electrical_length_rad", Real(kl)), ("peak_to_average_current_square_factor", Real(0.5))],
    ))
}

fn rayleigh(p: &Inputs) -> Formula {
    let (radius, epsilon_r) = (get(p, "radius_m"), get(p, "sphere_epsilon_r"));
    let size = 2.0 * PI * get(p, "frequency_hz") * radius / C0;
    let internal_size = size * epsilon_r.sqrt();
    if size.max(internal_size) > 0.1 {
        return Err("rayleigh_sphere requires both k0*a <= 0.1 and sqrt(epsilon_r)*k0*a <= 0.1".into());
    }
    let contrast = (epsilon_r - 1.0) / (epsilon_r + 2.0);
    let efficiency = 8.0 / 3.0 * size.powf(4.0) * contrast.powi(2);
    Ok((
        vec![
            ("polarizability_f_m2", Real(4.0 * PI * EPS0 * radius.powf(3.0) * contrast)),
            ("scattering_cross_section_m2", Real(PI * radius.powi(2) * efficiency)),
            ("scattering_efficiency", Real(efficiency)),
        ],
        vec![
            ("exterior_size_parameter", Real(size)),
            ("interior_size_parameter", Real(internal_size)),
            ("no_contrast_limit", Text("epsilon_r = 1 produces zero dipole polarizability and scattering")),
            (
                "omitted_terms",
                Text("Leading electric dipole only; no finite-size multipoles or dynamic polarizability"),
            ),
        ],
    ))
}

static EVALUATORS: [Evaluator; 7] = [
    Evaluator {
        id: "coulomb_point",
        name: "Point-charge potential and radial field",
        exactness: "R",
        model: "Electrostatic Poisson reduction in a homogeneous infinite medium; elementary representation",
        parameters: &[number("charge_c", "C", Bound::F(-1e3), Bound::F(1e3)), length("distance_m"), relative("epsilon_r")],
        example: || json!({"charge_c": 1e-9, "distance_m": 0.1}),
        assumptions: &[
            "Point source at the origin; observation excludes the singularity",
            "Real positive homogeneous permittivity; potential zero at infinity",
        ],
        equations: &["V=q/(4*pi*epsilon*r)", "E_r=q/(4*pi*epsilon*r^2)"],
        proof: &[
            "Integrate Gauss's law over a concentric sphere",
            "Integrate E_r=-dV/dr with V(infinity)=0; Poisson uniqueness fixes the solution",
        ],
        extensions: &["Superpose finitely many charges", "Replace the kernel with a boundary-specific Green function"],
        references: &["https://farside.ph.utexas.edu/teaching/316/lectures/node17.html"],
        function: coulomb,
    },
    Evaluator {
        id: "fresnel_normal",
        name: "Normal-incidence Fresnel interface",
        exactness: "E0",
        model: "Vector Maxwell plane-wave matching at one planar lossless interface",
        parameters: &[
            number("eta1_ohm", "ohm", Bound::F(1e-9), Bound::F(1e9)),
            number("eta2_ohm", "ohm", Bound::F(1e-9), Bound::F(1e9)),
        ],
        example: || json!({"eta1_ohm": ETA0, "eta2_ohm": ETA0 / 1.5}),
        assumptions: &[
            "Real positive wave impedances and semi-infinite homogeneous media",
            "Electric amplitudes use the same fixed tangential axis; normal incidence; no sheet current",
        ],
        equations: &["r=(eta2-eta1)/(eta2+eta1); t=2*eta2/(eta2+eta1)", "R=r^2; T=(eta1/eta2)*t^2; R+T=1"],
        proof: &[
            "Continuity gives 1+r=t and (1-r)/eta1=t/eta2",
            "Solve this two-equation system and compare time-averaged normal Poynting fluxes",
        ],
        extensions: &[
            "Use polarization-specific admittances at oblique incidence",
            "Cascade finite layer matrices after choosing passive square-root branches",
        ],
        references: &["https://farside.ph.utexas.edu/teaching/em/lectures/node104.html"],
        function: fresnel,
    },
    Evaluator {
        id: "coax_tem",
        name: "Ideal coaxial TEM parameters",
        exactness: "E0",
        model: "Pure TEM solution between concentric perfect conductors",
        parameters: &[length("inner_radius_m"), length("outer_radius_m"), relative("epsilon_r"), relative("mu_r")],
        example: || json!({"inner_radius_m": 0.001, "outer_radius_m": 0.0023}),
        assumptions: &[
            "Infinite uniform coax; PEC walls; homogeneous lossless nondispersive fill",
            "Pure TEM excitation; this API does not establish single-mode operation or finite-line termination behavior",
        ],
        equations: &["C'=2*pi*epsilon/log(b/a); L'=mu*log(b/a)/(2*pi)", "Z0=sqrt(L'/C'); v=1/sqrt(L'*C')"],
        proof: &[
            "Solve radial Laplace potential with prescribed conductor voltage",
            "Integrate displacement flux and Ampere's azimuthal field; substitute the resulting transverse fields into Maxwell's equations",
        ],
        extensions: &[
            "Add finite-line reflection using telegrapher equations",
            "Conductor loss and higher-order modes require separate models",
        ],
        references: &[
            "https://ocw.mit.edu/courses/res-6-002-electromagnetic-field-theory-a-problem-solving-approach-spring-2008/bf398fbfc5f77df7e0f14d42b6797e25_MITRES_6_002S08_chapter8.pdf",
        ],
        function: coax,
    },
    Evaluator {
        id: "rectangular_waveguide",
        name: "Rectangular PEC waveguide dispersion",
        exactness: "E0",
        model: "Separated vector Maxwell TE/TM eigenmode in a uniform rectangular guide",
        parameters: &[
            length("width_m"),
            length("height_m"),
            frequency("frequency_hz"),
            MODE,
            index("m"),
            index("n"),
            relative("epsilon_r"),
            relative("mu_r"),
        ],
        example: || json!({"width_m": 0.02286, "height_m": 0.01016, "frequency_hz": 1e10, "mode": "TE", "m": 1, "n": 0}),
        assumptions: &[
            "Infinite uniform guide; PEC walls; homogeneous positive lossless nondispersive fill",
            "For +z the spatial factor is exp(-gamma*z), gamma=alpha+j*beta; evanescent branch decays",
            "At cutoff TE impedance diverges (null); TM impedance is zero; propagating group velocity is not assigned below cutoff",
        ],
        equations: &[
            "kc=pi*sqrt((m/a)^2+(n/b)^2); fc=kc/(2*pi*sqrt(mu*epsilon))",
            "gamma^2=kc^2-omega^2*mu*epsilon; Z_TE=j*omega*mu/gamma; Z_TM=gamma/(j*omega*epsilon)",
        ],
        proof: &[
            "Separate the transverse Helmholtz equation into sine/cosine eigenfunctions",
            "PEC boundary conditions quantize the transverse wavenumber; reconstruct transverse fields with Maxwell curls",
        ],
        extensions: &[
            "Superpose modes with explicit source overlaps",
            "Discontinuities require mode matching; finite conductivity changes loss and dispersion",
        ],
        references: &["https://farside.ph.utexas.edu/teaching/em/lectures/node105.html"],
        function: waveguide,
    },
    Evaluator {
        id: "skin_depth",
        name: "Good-conductor half-space skin depth",
        exactness: "R",
        model: "MQS magnetic diffusion with displacement current neglected",
        parameters: &[
            frequency("frequency_hz"),
            number("conductivity_s_m", "S/m", Bound::F(1e-12), Bound::F(1e12)),
            relative("epsilon_r"),
            relative("mu_r"),
        ],
        example: || json!({"frequency_hz": 1e6, "conductivity_s_m": 5.8e7}),
        assumptions: &[
            "Uniform conducting half-space; real constant positive conductivity, permittivity and permeability",
            "Admission requires sigma/(omega*epsilon)>=1000; this selected threshold is not a universal approximation-error bound",
            "exp(j*omega*t) gives Zs=(1+j)/(sigma*delta); no anomalous skin effect or finite-thickness correction",
        ],
        equations: &["delta=sqrt(2/(omega*mu*sigma))", "gamma=(1+j)/delta; Zs=(1+j)/(sigma*delta)"],
        proof: &[
            "Drop displacement current from Ampere's law and combine with Faraday's law",
            "Select the decaying diffusion root in the conductor and form the tangential E/H ratio",
        ],
        extensions: &[
            "Restore displacement current for exact lossy plane-wave propagation",
            "Use cylindrical Bessel functions for round-wire internal impedance",
        ],
        references: &["https://farside.ph.utexas.edu/teaching/em/lectures/node102.html"],
        function: skin,
    },
    Evaluator {
        id: "hertzian_dipole",
        name: "Prescribed short-current dipole radiation",
        exactness: "R",
        model: "Uniform electrically short prescribed current moment; integrated leading far field",
        parameters: &[
            frequency("frequency_hz"),
            number("current_peak_a", "A", Bound::I(0), Bound::F(1e6)),
            length("length_m"),
        ],
        example: || json!({"frequency_hz": 1e8, "current_peak_a": 1, "length_m": 0.01}),
        assumptions: &[
            "Vacuum, isolated straight prescribed uniform current; peak current amplitude",
            "Admission requires k0*l<=0.1; this does not compute the true finite-wire feed current",
            "Only radiation quantities integrated at infinity; no near-field or input-reactance result",
        ],
        equations: &["Rrad=eta0*(k0*l)^2/(6*pi)", "Prad=Ipeak^2*Rrad/2; Dmax=3/2"],
        proof: &[
            "Expand the retarded potential for an electrically short prescribed source",
            "Use the transverse 1/r fields and integrate the sin(theta)^2 Poynting pattern over solid angle",
        ],
        extensions: &[
            "Retain complete ideal point-dipole near fields",
            "Integrate an explicitly prescribed extended current; solving the actual wire current needs an integral equation",
        ],
        references: &["https://farside.ph.utexas.edu/teaching/em/lectures/node94.html"],
        function: dipole,
    },
    Evaluator {
        id: "rayleigh_sphere",
        name: "Rayleigh scattering by a dielectric sphere",
        exactness: "A",
        model: "Leading electric dipole in the small exterior and interior size-parameter expansion",
        parameters: &[
            frequency("frequency_hz"),
            length("radius_m"),
            number("sphere_epsilon_r", "1", Bound::F(1e-6), Bound::F(1e6)),
        ],
        example: || json!({"frequency_hz": 1e9, "radius_m": 0.001, "sphere_epsilon_r": 2.25}),
        assumptions: &[
            "Homogeneous nonmagnetic positive real dielectric sphere in vacuum",
            "Requires k0*a<=0.1 and sqrt(epsilon_r)*k0*a<=0.1; no lossy/plasmonic spheres",
            "Leading sigma scales as k0^4*a^6; finite-size corrections are omitted, not an exact Mie result",
        ],
        equations: &[
            "alpha=4*pi*epsilon0*a^3*(epsilon_r-1)/(epsilon_r+2)",
            "sigma=(8*pi/3)*k0^4*a^6*((epsilon_r-1)/(epsilon_r+2))^2",
        ],
        proof: &[
            "Match the static l=1 potentials and displacement flux at the spherical interface",
            "Use the induced dipole's radiation and divide integrated scattered power by incident intensity",
        ],
        extensions: &[
            "Expand the Mie coefficients to include dynamic dipole and higher multipoles",
            "Use full Mie series when either size parameter is no longer small",
        ],
        references: &["https://web2.ph.utexas.edu/~vadim/Classes/2024f-emt/polscat.pdf"],
        function: rayleigh,
    },
];

fn lookup(id: Option<&str>) -> Result<&'static Evaluator> {
    id.and_then(|id| EVALUATORS.iter().find(|item| item.id == id)).ok_or_else(|| UNKNOWN.to_string())
}

fn conventions() -> Value {
    json!({"units": "SI", "time": "exp(j*omega*t)", "amplitudes": "peak"})
}

/// Original `list_evaluators()`: fresh discovery records; no formula is executed.
pub fn list_evaluators() -> Value {
    EVALUATORS
        .iter()
        .map(|item| json!({"id": item.id, "name": item.name, "exactness_class": item.exactness}))
        .collect()
}

/// Original `describe(id)`: SI request schema, derivation, scope and expansions.
pub fn describe(id: &str) -> Result<Value> {
    let item = lookup(Some(id))?;
    let properties: Map<String, Value> =
        item.parameters.iter().map(|parameter| (parameter.name.to_string(), parameter.schema())).collect();
    let required: Vec<&str> =
        item.parameters.iter().filter(|parameter| parameter.default.is_none()).map(|parameter| parameter.name).collect();
    Ok(json!({
        "schema": SCHEMA, "id": item.id, "name": item.name,
        "exactness_class": item.exactness, "model": item.model,
        "conventions": conventions(),
        "input_schema": {"type": "object", "additionalProperties": false, "required": required, "properties": properties},
        "example_request": {"evaluator": item.id, "inputs": (item.example)()},
        "assumptions": item.assumptions, "equations": item.equations,
        "proof_outline": item.proof, "extensions": item.extensions, "references": item.references,
        "constants": {"c0_m_s": C0, "epsilon0_f_m": EPS0, "mu0_h_m": MU0,
                      "source": "https://physics.nist.gov/cuu/pdf/all.pdf",
                      "note": "2022 CODATA epsilon0 rounded as published; mu0=1/(epsilon0*c0^2); uncertainty not propagated"},
    }))
}

/// The original service envelope: exactly `{evaluator, inputs}`.
pub fn evaluate(request: &Value) -> Result<Value> {
    match request.as_object() {
        Some(r) if r.len() == 2 && r.contains_key("evaluator") && r.contains_key("inputs") => {
            evaluate_inputs(&r["evaluator"], &r["inputs"])
        }
        _ => Err("Request must contain exactly evaluator and inputs".into()),
    }
}

/// Original `evaluate(evaluator_id, inputs)`: unknown fields, missing required
/// inputs, types, ranges and model domains reject; the caller's data is not changed.
pub fn evaluate_inputs(evaluator: &Value, inputs: &Value) -> Result<Value> {
    let item = lookup(evaluator.as_str())?;
    let Some(inputs) = inputs.as_object() else {
        return Err("inputs must be an object with string keys".into());
    };
    let mut unsupported: Vec<&str> = inputs
        .keys()
        .map(String::as_str)
        .filter(|key| !item.parameters.iter().any(|parameter| parameter.name == *key))
        .collect();
    if !unsupported.is_empty() {
        unsupported.sort_unstable();
        return Err(format!("Unsupported input fields: {}", unsupported.join(", ")));
    }
    // Declaration order fixes which refusal is reported first.
    let mut values = Map::new();
    for parameter in item.parameters {
        let value = match (inputs.get(parameter.name), parameter.default) {
            (Some(value), _) => parameter.read(value)?,
            (None, Some(default)) => parameter.read(&Value::from(default))?,
            (None, None) => return Err(format!("Missing required input: {}", parameter.name)),
        };
        values.insert(parameter.name.to_string(), value);
    }
    let (outputs, checks) = (item.function)(&values)?;
    let (outputs, checks) = (fields(outputs)?, fields(checks)?);
    Ok(json!({
        "schema": SCHEMA, "evaluator": item.id, "exactness_class": item.exactness,
        "model": item.model, "conventions": conventions(),
        "inputs": values, "outputs": outputs, "checks": checks,
        "assumptions": item.assumptions, "evidence_scope": EVIDENCE,
    }))
}

/// Serialize named results, refusing nonfinite numbers instead of emitting null.
fn fields(items: Fields) -> Result<Value> {
    let real = |x: f64| Number::from_f64(x).map(Value::Number).ok_or_else(|| NONFINITE.to_string());
    let mut object = Map::new();
    for (key, item) in items {
        let value = match item {
            Real(x) => real(x)?,
            Complex(re, im) => {
                let (re, im) = (real(re)?, real(im)?);
                json!({"real": re, "imag": im})
            }
            Text(text) => Value::from(text),
            Null => Value::Null,
        };
        object.insert(key.to_string(), value);
    }
    Ok(Value::Object(object))
}
