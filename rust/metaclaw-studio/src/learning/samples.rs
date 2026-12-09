//! Single-sample analytical methods without an editable RLC circuit.
//! Ported operation-for-operation from `shared/rf-learning/rf-engine.mjs`.
use super::complex::{ONE, ZERO, abs, add, conj, div, inv, js_max, js_min, mul, scale, sub, value, z};
use super::engine::{choose, finite, positive};
use super::json::{check, merge, num, obj, opt, strs};
use serde_json::Value;
use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

const C0: f64 = 299_792_458.0;
const EPS64: f64 = 64.0 * f64::EPSILON;

/// Rollett/Edwards–Sinsky stability and transducer gain at one manual sample.
pub struct TwoPortInput {
    pub f_hz: f64,
    pub z0_ohm: f64,
    /// S11, S21, S12, S22, ΓS, ΓL as (re, im).
    pub values: [(f64, f64); 6],
}
pub fn two_port_sample(input: &TwoPortInput) -> Result<Value, String> {
    positive(input.f_hz, "sample frequency")?;
    positive(input.z0_ohm, "real reference impedance")?;
    const NAMES: [&str; 6] = ["s11", "s21", "s12", "s22", "gammaSource", "gammaLoad"];
    let mut read = [ZERO; 6];
    for (i, (re, im)) in input.values.iter().enumerate() {
        read[i] = z(
            finite(*re, &format!("{} real part", NAMES[i]))?,
            finite(*im, &format!("{} imaginary part", NAMES[i]))?,
        );
    }
    let [s11, s21, s12, s22, gs, gl] = read;
    if abs(gs) >= 1.0 || abs(gl) >= 1.0 {
        return Err("Source and load reflections must have magnitude < 1 (strictly passive finite terminations)".into());
    }
    let square = |a| {
        let m = abs(a);
        m * m
    };
    let coupling = mul(s12, s21);
    let delta = sub(mul(s11, s22), coupling);
    let delta_magnitude = abs(delta);
    let coupling_magnitude = abs(s12) * abs(s21);
    let mu_residual = sub(s22, mul(conj(s11), delta));
    let mu_prime_residual = sub(s11, mul(conj(s22), delta));
    let ratio = |numerator: f64, denominator: f64, scale_value: f64| {
        let threshold = EPS64 * js_max(1.0, scale_value);
        let undefined = denominator <= threshold;
        let v = if undefined { None } else { Some(numerator / denominator) };
        let status = if undefined { "UNDEFINED_NEAR_ZERO_DENOMINATOR" } else { "DEFINED" };
        (v, obj([
            ("value", opt(v)),
            ("status", status.into()),
            ("numerator", num(numerator)),
            ("denominator", num(denominator)),
            ("threshold", num(threshold)),
        ]))
    };
    let (k, k_value) = ratio(
        1.0 - square(s11) - square(s22) + square(delta),
        2.0 * coupling_magnitude,
        2.0 * coupling_magnitude,
    );
    let (mu, mu_value) = ratio(
        1.0 - square(s11),
        abs(mu_residual) + coupling_magnitude,
        abs(s22) + abs(s11) * delta_magnitude + coupling_magnitude,
    );
    let (mu_prime, mu_prime_value) = ratio(
        1.0 - square(s22),
        abs(mu_prime_residual) + coupling_magnitude,
        abs(s11) + abs(s22) * delta_magnitude + coupling_magnitude,
    );
    // A failed unconditional criterion is not evidence of actual oscillation.
    let mut classification = "UNDETERMINED_NEAR_BOUNDARY";
    let mut criterion = "MU_AND_MU_PRIME";
    let classify = |margin: f64, current: &'static str| {
        if margin > EPS64 {
            "UNCONDITIONALLY_STABLE_AT_SAMPLE"
        } else if margin < -EPS64 {
            "POTENTIALLY_UNSTABLE_AT_SAMPLE"
        } else {
            current
        }
    };
    if abs(s12) == 0.0 || abs(s21) == 0.0 {
        criterion = "ZERO_COUPLING_PORT_REFLECTION_LIMIT";
        classification = classify(1.0 - js_max(abs(s11), abs(s22)), classification);
    } else if let (Some(mu), Some(mu_prime)) = (mu, mu_prime) {
        classification = classify(js_min(mu, mu_prime) - 1.0, classification);
        // An independent K/Delta disagreement indicates unresolved arithmetic.
        if let Some(k) = k
            && (k - 1.0).abs() > EPS64
            && (delta_magnitude - 1.0).abs() > EPS64
        {
            let stable_k = k > 1.0 && delta_magnitude < 1.0;
            if (classification == "UNCONDITIONALLY_STABLE_AT_SAMPLE" && !stable_k)
                || (classification == "POTENTIALLY_UNSTABLE_AT_SAMPLE" && stable_k)
            {
                classification = "UNDETERMINED_NUMERICAL_DEGENERACY";
            }
        }
    } else {
        classification = "UNDETERMINED_NUMERICAL_DEGENERACY";
    }
    let direct = mul(sub(ONE, mul(s11, gs)), sub(ONE, mul(s22, gl)));
    let feedback = mul(coupling, mul(gs, gl));
    let denominator = sub(direct, feedback);
    let gain_threshold = EPS64 * js_max(1.0, abs(direct) + abs(feedback));
    let numerator = (1.0 - square(gs)) * square(s21) * (1.0 - square(gl));
    let singular = abs(denominator) <= gain_threshold;
    let linear = if singular { None } else { Some(numerator / square(denominator)) };
    if linear == Some(0.0) && abs(s21) != 0.0 {
        return Err("Gain underflow: sample exceeds the supported numerical dynamic range".into());
    }
    let zero = linear == Some(0.0);
    let gain = obj([
        ("linear", opt(linear)),
        ("db", opt(linear.filter(|v| *v != 0.0).map(|v| 10.0 * v.log10()))),
        (
            "status",
            if singular {
                "UNDEFINED_NEAR_SINGULAR_TERMINATION"
            } else if zero {
                "ZERO_TRANSMISSION"
            } else {
                "DEFINED"
            }
            .into(),
        ),
        (
            "db_status",
            if singular {
                "UNDEFINED"
            } else if zero {
                "NEGATIVE_INFINITY_EXACT_ZERO"
            } else {
                "FINITE"
            }
            .into(),
        ),
    ]);
    let impedance = |gamma| div(add(ONE, gamma), sub(ONE, gamma)).map(|v| value(scale(v, input.z0_ohm)));
    let output = obj([
        ("frequency_hz", num(input.f_hz)),
        ("reference_impedance_ohm", num(input.z0_ohm)),
        ("wave_definition", "rms_real_reference_power".into()),
        ("phasor", "exp_positive_jwt".into()),
        ("input_origin", "MANUAL_ANALYTICAL_SAMPLE".into()),
        ("scope", "MANUAL_TWO_PORT_SAMPLE_ANALYSIS".into()),
        ("model_domain_status", "UNQUALIFIED_MANUAL_SAMPLE".into()),
        ("physical_success", false.into()),
        ("source_impedance_ohm", impedance(gs)?),
        ("load_impedance_ohm", impedance(gl)?),
        ("delta", value(delta)),
        ("delta_magnitude", num(delta_magnitude)),
        ("k", k_value),
        ("mu", mu_value),
        ("mu_prime", mu_prime_value),
        ("gain", gain),
        (
            "stability",
            obj([
                ("classification", classification.into()),
                ("criterion", criterion.into()),
                ("comparison_tolerance", num(EPS64)),
                ("scope", "TWO_PORT_UNCONDITIONAL_CRITERION_AT_ONE_FREQUENCY".into()),
            ]),
        ),
        (
            "intermediates",
            obj([
                ("coupling", value(coupling)),
                ("mu_residual", value(mu_residual)),
                ("mu_prime_residual", value(mu_prime_residual)),
                ("gain_numerator", num(numerator)),
                ("gain_denominator", value(denominator)),
                ("gain_denominator_magnitude", num(abs(denominator))),
                ("gain_denominator_threshold", num(gain_threshold)),
                ("arithmetic_relative_tolerance", num(EPS64)),
            ]),
        ),
    ]);
    check(&output, "two-port intermediate")?;
    Ok(output)
}

/// ECMAScript wrap to (−π, π] with −0 normalized.
fn wrap_phase(v: f64) -> f64 {
    let r = -((((-v + PI) % (2.0 * PI)) + 2.0 * PI) % (2.0 * PI) - PI);
    if r == 0.0 { 0.0 } else { r }
}
pub struct PhaseInput<'a> {
    pub f_hz: f64,
    pub z0_ohm: f64,
    pub h0: (f64, f64),
    pub h1: (f64, f64),
    pub reference_planes: &'a str,
}
pub fn phase_state_sample(input: &PhaseInput) -> Result<Value, String> {
    positive(input.f_hz, "Sample frequency")?;
    positive(input.z0_ohm, "Common real reference impedance")?;
    if input.reference_planes != "same_declared_planes" {
        return Err("Both states require the same declared reference planes, frequency and power-wave normalization".into());
    }
    let ((h0_re, h0_im), (h1_re, h1_im)) = (input.h0, input.h1);
    for (name, v) in [("h0Re", h0_re), ("h0Im", h0_im), ("h1Re", h1_re), ("h1Im", h1_im)] {
        finite(v, name)?;
    }
    // This fixed amplitude floor matches the existing phase_cell evaluator;
    // it is an operational phase-validity threshold, not a model uncertainty.
    let floor = 1e-9;
    let magnitudes = [h0_re.hypot(h0_im), h1_re.hypot(h1_im)];
    if !magnitudes.iter().all(|m| m.is_finite()) {
        return Err("Transmission magnitude overflow".into());
    }
    let defined = magnitudes.iter().all(|m| *m >= floor);
    let relative = defined.then(|| wrap_phase(h1_im.atan2(h1_re) - h0_im.atan2(h0_re)));
    let states = magnitudes
        .iter()
        .enumerate()
        .map(|(bit, &m)| {
            let (re, im) = if bit == 1 { (h1_re, h1_im) } else { (h0_re, h0_im) };
            let null = m < floor;
            obj([
                ("bit", num(bit as f64)),
                ("transmission_magnitude", num(m)),
                ("phase_status", if null { "TRANSMISSION_NULL" } else { "DEFINED" }.into()),
                ("transmission_phase_rad", if null { Value::Null } else { num(im.atan2(re)) }),
                ("insertion_loss_db", if null { Value::Null } else { num(-20.0 * m.log10()) }),
            ])
        })
        .collect();
    Ok(obj([
        ("frequency_hz", num(input.f_hz)),
        ("reference_impedance_ohm", num(input.z0_ohm)),
        ("wave_definition", "rms_real_reference_power".into()),
        ("phasor", "exp_positive_jwt".into()),
        ("reference_planes", "USER_DECLARED_SAME_PLANES_NOT_VERIFIED".into()),
        ("input_origin", "MANUAL_ANALYTICAL_SAMPLE".into()),
        ("model_domain_status", "UNQUALIFIED_MANUAL_SAMPLE".into()),
        ("scope", "MANUAL_TWO_STATE_ANALYTICAL_SAMPLE".into()),
        ("physical_success", false.into()),
        ("transmission_floor_amplitude", num(floor)),
        ("paired_status", if defined { "DEFINED" } else { "TRANSMISSION_NULL" }.into()),
        ("relative_phase_rad", opt(relative)),
        ("phase_error_rad", opt(relative.map(|r| wrap_phase(r - PI)))),
        (
            "amplitude_imbalance_db",
            opt(defined.then(|| 20.0 * (magnitudes[1].log10() - magnitudes[0].log10()))),
        ),
        ("states", Value::Array(states)),
        (
            "intermediates",
            obj([
                ("target_relative_phase_rad", num(PI)),
                ("phase_interval", "(-pi, pi]".into()),
                (
                    "source_locator",
                    "metaclaw_solvers.rfic_array.phase_cell.phase_error / TRANSMISSION_FLOOR; supplied EQ15".into(),
                ),
                (
                    "applicability",
                    "Two manual H=S21 samples at common declared planes, frequency and real reference; no native source attached".into(),
                ),
            ]),
        ),
    ]))
}

pub struct PowerInput<'a> {
    pub f_hz: f64,
    pub pin_w: f64,
    pub pout_w: f64,
    pub pdc_w: f64,
    pub power_convention: &'a str,
    pub energy_boundary: &'a str,
}
pub fn active_power_accounting(input: &PowerInput) -> Result<Value, String> {
    let PowerInput { f_hz, pin_w, pout_w, pdc_w, power_convention, energy_boundary } = *input;
    positive(f_hz, "Fundamental sample frequency")?;
    positive(pdc_w, "Total absorbed DC power")?;
    finite(pin_w, "Accepted fundamental input power")?;
    finite(pout_w, "Delivered fundamental output power")?;
    if pin_w < 0.0 || pout_w < 0.0 {
        return Err("Fundamental RF powers must be nonnegative watts".into());
    }
    if power_convention != "accepted_fundamental_dut_boundary" {
        return Err("Declare accepted fundamental input and delivered fundamental output at the DUT boundary; available/incident power is not interchangeable".into());
    }
    if energy_boundary != "steady_state_no_other_power_inputs" {
        return Err("Energy diagnostic requires declared steady state with all DC supplies included and no other power inputs".into());
    }
    let ratio = |numerator: f64, denominator: f64, label: &str| {
        let v = numerator / denominator;
        if !v.is_finite() || (numerator != 0.0 && v == 0.0) {
            return Err(format!("{label} outside supported finite numerical range"));
        }
        Ok(if v == 0.0 { 0.0 } else { v })
    };
    let added_w = pout_w - pin_w;
    let efficiency = ratio(pout_w, pdc_w, "DC efficiency")?;
    let pae = ratio(added_w, pdc_w, "PAE")?;
    let gain = if pin_w == 0.0 { None } else { Some(ratio(pout_w, pin_w, "Power gain")?) };
    let gain_db = (pin_w != 0.0 && pout_w != 0.0).then(|| 10.0 * (pout_w.log10() - pin_w.log10()));
    // Normalize before summing to avoid overflowing Pin+Pdc. This residual
    // includes unreported harmonics and other outputs as well as dissipation;
    // it is not a calorimetric measurement or a modeled device loss.
    let scale_w = js_max(js_max(pin_w, pout_w), pdc_w);
    let residual = pin_w / scale_w + pdc_w / scale_w - pout_w / scale_w;
    let tolerance = EPS64;
    let residual_w = residual * scale_w;
    let status = if residual < -tolerance {
        "INCONSISTENT_WITH_DECLARED_ENERGY_BOUNDARY"
    } else if residual > tolerance {
        "NECESSARY_ENERGY_INEQUALITY_SATISFIED_ONLY"
    } else {
        "UNRESOLVED_AT_ARITHMETIC_BOUNDARY"
    };
    let mut diagnostics = Vec::new();
    let diagnostic = |code: &str, meaning: &str| obj([("code", code.into()), ("meaning", meaning.into())]);
    if pae < 0.0 {
        diagnostics.push(diagnostic("NEGATIVE_POWER_ADDED", "Output is below accepted input; signed PAE is retained"));
    }
    if efficiency > 1.0 {
        diagnostics.push(diagnostic(
            "OUTPUT_EXCEEDS_DC_ONLY",
            "DC efficiency above unity alone is not an energy violation; accepted RF input also supplies power",
        ));
    }
    if residual < -tolerance {
        diagnostics.push(diagnostic(
            "OUTPUT_EXCEEDS_DECLARED_TOTAL_INPUT",
            "Recheck powers, planes, included supplies, other inputs and steady-state declaration; no source of the inconsistency is inferred",
        ));
    }
    let (zero_in, zero_out) = (pin_w == 0.0, pout_w == 0.0);
    let output = obj([
        ("frequency_hz", num(f_hz)),
        (
            "powers_W",
            obj([
                ("accepted_input_fundamental", num(pin_w)),
                ("delivered_output_fundamental", num(pout_w)),
                ("total_absorbed_dc", num(pdc_w)),
            ]),
        ),
        ("input_origin", "MANUAL_ANALYTICAL_SAMPLE".into()),
        ("scope", "MANUAL_ACTIVE_POWER_ACCOUNTING".into()),
        ("model_domain_status", "UNQUALIFIED_MANUAL_SAMPLE".into()),
        ("physical_success", false.into()),
        ("reference_planes", "USER_DECLARED_DUT_INPUT_OUTPUT_AND_ALL_DC_BOUNDARIES_NOT_VERIFIED".into()),
        ("power_convention", power_convention.into()),
        ("energy_boundary", energy_boundary.into()),
        (
            "gain",
            obj([
                ("linear", opt(gain)),
                ("db", opt(gain_db)),
                (
                    "status",
                    if zero_in {
                        "UNDEFINED_ZERO_INPUT"
                    } else if zero_out {
                        "ZERO_OUTPUT"
                    } else {
                        "DEFINED"
                    }
                    .into(),
                ),
                (
                    "db_status",
                    if zero_in {
                        "UNDEFINED"
                    } else if zero_out {
                        "NEGATIVE_INFINITY_EXACT_ZERO"
                    } else {
                        "FINITE"
                    }
                    .into(),
                ),
                (
                    "definition",
                    "Operating fundamental power gain Pout/Pin using accepted input; not transducer or available gain".into(),
                ),
            ]),
        ),
        (
            "dc_efficiency",
            obj([
                ("ratio", num(efficiency)),
                ("percent", num(100.0 * efficiency)),
                ("definition", "Fundamental delivered output / total absorbed DC".into()),
            ]),
        ),
        (
            "pae",
            obj([
                ("ratio", num(pae)),
                ("percent", num(100.0 * pae)),
                ("power_added_W", num(added_w)),
                (
                    "definition",
                    "(Fundamental delivered output − accepted fundamental input) / total absorbed DC".into(),
                ),
            ]),
        ),
        (
            "energy_accounting",
            obj([
                ("status", status.into()),
                ("unaccounted_power_W", num(residual_w)),
                ("normalized_residual", num(residual)),
                ("normalization_power_W", num(scale_w)),
                ("arithmetic_tolerance_normalized", num(tolerance)),
                (
                    "scope",
                    "Necessary inequality only; omitted harmonic output, other outgoing power and dissipation are unresolved, not measured heat".into(),
                ),
            ]),
        ),
        ("diagnostics", Value::Array(diagnostics)),
        ("circuit_export_status", "UNSUPPORTED_NO_CIRCUIT_IN_THREE_MANUAL_POWERS".into()),
        ("physical_status", "UNSUPPORTED_NO_DEVICE_OR_PROCESS_MODEL".into()),
        (
            "intermediates",
            obj([
                (
                    "source_locator",
                    "Supplied SYSTEM_CODESIGN_HANDBOOK chapter09 intended-power analysis; SC29; Keysight 5989-7293".into(),
                ),
                (
                    "applicability",
                    "One manual fundamental sample and total DC average in watts at declared steady-state DUT boundaries".into(),
                ),
                (
                    "arithmetic_scope",
                    "Binary64 diagnostic tolerance only, not measurement uncertainty or an RF acceptance threshold".into(),
                ),
                (
                    "unsupported",
                    "No nonlinear simulation, measurement provenance, harmonics, compression curve, P1dB, saturation, model validity or RF qualification".into(),
                ),
            ]),
        ),
    ]);
    check(&output, "Power accounting output")?;
    Ok(output)
}

pub struct StubInput<'a> {
    pub f_hz: f64,
    pub z0_ohm: f64,
    pub load_re_ohm: f64,
    pub load_im_ohm: f64,
    pub termination: &'a str,
}
/// Half-period wrap to [0, π).
fn wrap_half(v: f64) -> f64 {
    let r = v % PI;
    let v = if r < 0.0 { r + PI } else { r };
    if v == PI || (v == 0.0 && v.is_sign_negative()) { 0.0 } else { v }
}
pub fn single_shunt_stub(input: &StubInput) -> Result<Value, String> {
    let StubInput { f_hz, z0_ohm, load_re_ohm, load_im_ohm, termination } = *input;
    positive(f_hz, "Match frequency")?;
    positive(z0_ohm, "Common line/stub/source impedance")?;
    finite(load_re_ohm, "Load resistance")?;
    finite(load_im_ohm, "Load reactance")?;
    if load_re_ohm < 0.0 {
        return Err("Passive load resistance must be nonnegative".into());
    }
    let termination = choose(termination, &["open", "short"], "stub termination")?;
    let common = obj([
        ("frequency_hz", num(f_hz)),
        ("reference_impedance_ohm", num(z0_ohm)),
        ("load_impedance_ohm", value(z(load_re_ohm, load_im_ohm))),
        ("stub_termination", termination.into()),
        ("phasor", "exp_positive_jwt".into()),
        ("scope", "MANUAL_LOSSLESS_SINGLE_FREQUENCY_STUB_ANALYSIS".into()),
        (
            "topology",
            "Real source Z0 at shunt junction; uniform Z0 line from junction to complex load; parallel Z0 stub to declared open/short end".into(),
        ),
        ("circuit_export_status", "UNSUPPORTED_DISTRIBUTED_GRAPH_AND_COMPLEX_LOAD_IN_RLC_EXPORTER".into()),
        ("physical_status", "UNSUPPORTED_PROCESS_CROSS_SECTION_PROPAGATION_AND_END_EFFECTS".into()),
        ("physical_success", false.into()),
        (
            "intermediates",
            obj([
                ("source_locator", "Supplied SYSTEM_CODESIGN_HANDBOOK chapter06; MIT6.013 section14.6 Example14.6.1".into()),
                ("electrical_length_period_rad", num(PI)),
                ("length_direction", "from_load_toward_source".into()),
                (
                    "reference_planes",
                    "Manual load plane and calculated shunt junction; not authenticated physical planes".into(),
                ),
                (
                    "assumptions",
                    "Lossless uniform lines, identical real Z0 for feed and stub, ideal open/short, no discontinuity/coupling/end effects".into(),
                ),
                (
                    "applicability",
                    "One fixed-frequency manual complex load; electrical lengths only, no physical length or bandwidth prediction".into(),
                ),
            ]),
        ),
    ]);
    if load_re_ohm == 0.0 {
        return Ok(merge(
            &common,
            obj([
                ("status", "NO_FINITE_LOSSLESS_MATCH".into()),
                ("solutions", Value::Array(vec![])),
                (
                    "reason",
                    "A purely reactive load absorbs no real power; lossless lines and stub cannot match a positive real source".into(),
                ),
            ]),
        ));
    }
    let load = z(load_re_ohm / z0_ohm, load_im_ohm / z0_ohm);
    if !load.re.is_finite() || !load.im.is_finite() || load.re <= 0.0 {
        return Err("Normalized load outside finite numerical domain".into());
    }
    if load_re_ohm == z0_ohm && load_im_ohm == 0.0 {
        return Ok(merge(
            &common,
            obj([
                ("status", "ALREADY_MATCHED_NO_STUB".into()),
                ("solutions", Value::Array(vec![])),
                (
                    "representative",
                    obj([
                        ("line_electrical_length_rad", num(0.0)),
                        ("stub_omitted", true.into()),
                        ("input_impedance_ohm", value(z(z0_ohm, 0.0))),
                        ("reflection", value(ZERO)),
                    ]),
                ),
                (
                    "reason",
                    "Any feed-line length preserves this match; omit the stub rather than invent two distinct solutions".into(),
                ),
            ]),
        ));
    }
    let gamma = div(sub(load, ONE), add(load, ONE))?;
    let rho = abs(gamma);
    // Near unit reflection the two g=1 intersections are numerically singular.
    // Refuse binary64-degenerate inputs instead of fabricating finite matches.
    if !(rho > 0.0 && rho < 1.0 - EPS64) {
        return Err("Numerically degenerate lossless matching circle".into());
    }
    let phase = gamma.im.atan2(gamma.re);
    let angle = (-rho).acos();
    let tolerance = 1e-9;
    let open = termination == "open";
    let mut solutions = Vec::new();
    for alpha in [angle, -angle] {
        let theta = wrap_half((phase - alpha) / 2.0);
        let (c, s) = (theta.cos(), theta.sin());
        // Direct ABCD admittance evaluation, independent of the circle equation.
        let y = div(add(z(c, 0.0), mul(z(0.0, s), load)), add(scale(load, c), z(0.0, s)))?;
        let wanted = -y.im;
        let stub_theta = if open { wrap_half(wanted.atan()) } else { 1f64.atan2(-wanted) };
        let (sc, ss) = (stub_theta.cos(), stub_theta.sin());
        let b = if open { ss / sc } else { -sc / ss };
        let total = add(y, z(0.0, b));
        let zin = inv(total)?;
        let reflection = div(sub(zin, ONE), add(zin, ONE))?;
        let error = js_max(js_max((total.re - 1.0).abs(), total.im.abs()), abs(reflection));
        if ![theta, stub_theta, y.re, y.im, b, zin.re, zin.im, error].iter().all(|v| v.is_finite())
            || !(0.0..PI).contains(&theta)
            || !(0.0..PI).contains(&stub_theta)
            || error > tolerance
        {
            return Err("Stub synthesis did not establish a numerically resolved matched input".into());
        }
        let input_z = scale(zin, z0_ohm);
        if !input_z.re.is_finite() || !input_z.im.is_finite() {
            return Err("Matched input impedance overflow".into());
        }
        let network = obj([
            ("order_from_source", strs(&["shunt_stub_at_junction", "feed_line", "complex_load"])),
            ("source_resistance_ohm", num(z0_ohm)),
            ("feed_line_z0_ohm", num(z0_ohm)),
            ("feed_line_electrical_length_rad", num(theta)),
            ("shunt_stub_z0_ohm", num(z0_ohm)),
            ("shunt_stub_electrical_length_rad", num(stub_theta)),
            ("shunt_stub_termination", termination.into()),
            ("load_impedance_ohm", value(z(load_re_ohm, load_im_ohm))),
            ("frequency_hz", num(f_hz)),
        ]);
        let solution = obj([
            ("line_electrical_length_rad", num(theta)),
            ("line_wavelength_fraction", num(theta / (2.0 * PI))),
            ("stub_electrical_length_rad", num(stub_theta)),
            ("stub_wavelength_fraction", num(stub_theta / (2.0 * PI))),
            ("network_parameters", network),
            ("transformed_load_admittance_normalized", value(y)),
            ("stub_susceptance_normalized", num(b)),
            ("total_input_admittance_normalized", value(total)),
            ("input_impedance_ohm", value(input_z)),
            ("reflection", value(reflection)),
            ("reflection_magnitude", num(abs(reflection))),
            ("arithmetic_residual", num(error)),
            ("arithmetic_tolerance", num(tolerance)),
            ("status", "MATCHED_AT_DECLARED_SAMPLE_WITHIN_ARITHMETIC_TOLERANCE".into()),
        ]);
        solutions.push((theta, solution));
    }
    // Stable sort by line length, as Array.prototype.sort.
    solutions.sort_by(|a, b| a.0.total_cmp(&b.0));
    if solutions[0].0 == solutions[1].0 {
        return Err("Distinct matching branches are numerically unresolved".into());
    }
    let solutions = solutions
        .into_iter()
        .enumerate()
        .map(|(index, (_, s))| merge(&obj([("branch", num((index + 1) as f64))]), s))
        .collect();
    Ok(merge(
        &common,
        obj([
            ("status", "TWO_SOLUTIONS".into()),
            ("solutions", Value::Array(solutions)),
            ("load_reflection", value(gamma)),
            ("load_reflection_magnitude", num(rho)),
            (
                "arithmetic_scope",
                "Binary64 residual check only; not an uncertainty bound or physical matching tolerance".into(),
            ),
        ]),
    ))
}

pub struct WilkinsonInput<'a> {
    pub design_frequency_hz: f64,
    pub f_hz: f64,
    pub z0_ohm: f64,
    pub reference_planes: &'a str,
}
pub fn equal_wilkinson(input: &WilkinsonInput) -> Result<Value, String> {
    let WilkinsonInput { design_frequency_hz, f_hz, z0_ohm, reference_planes } = *input;
    positive(design_frequency_hz, "design frequency")?;
    positive(f_hz, "sample frequency")?;
    positive(z0_ohm, "common real reference impedance")?;
    choose(reference_planes, &["ideal_junction_and_branch_ends"], "reference planes")?;
    let ratio = f_hz / design_frequency_hz;
    let theta = PI / 2.0 * ratio;
    if !(ratio > 0.0 && ratio <= 4.0) || !theta.is_finite() {
        return Err("Wilkinson lesson requires 0 < f/f0 <= 4".into());
    }
    let branch_z = SQRT_2 * z0_ohm;
    let resistance = 2.0 * z0_ohm;
    positive(branch_z, "branch impedance")?;
    positive(resistance, "isolation resistance")?;
    if (branch_z / z0_ohm - SQRT_2).abs() > 8.0 * f64::EPSILON || resistance / z0_ohm != 2.0 {
        return Err("Impedance scale cannot resolve the declared ideal topology".into());
    }
    let (co, si) = (theta.cos(), theta.sin());
    let den = z(3.0 / SQRT_2 * co, 2.0 * si);
    // Orthonormal output modes e=(2+3)/sqrt(2), o=(2-3)/sqrt(2).
    // Even-mode ABCD: A=c/sqrt(2), B=jZ0*s, C=j*s/Z0, D=sqrt(2)*c.
    // Odd mode: a short-ended branch in parallel with Riso/2 = Z0.
    // These sin/cos forms stay finite at half-wave points; no cot/tan poles.
    let s11 = div(z(-co / SQRT_2, 0.0), den)?;
    let see = div(z(co / SQRT_2, 0.0), den)?;
    let s1e = div(z(2.0, 0.0), den)?;
    let soo = div(z(-co, 0.0), z(co, 2.0 * SQRT_2 * si))?;
    let cross = scale(s1e, 1.0 / SQRT_2);
    let own = scale(add(see, soo), 0.5);
    let isolation = scale(sub(see, soo), 0.5);
    let matrix = [[s11, cross, cross], [cross, own, isolation], [cross, isolation, own]];
    let norm = |v: super::complex::C| v.re * v.re + v.im * v.im;
    let excitation = |id: &str, incident: [super::complex::C; 3]| {
        let outgoing = matrix.map(|row| (0..3).fold(ZERO, |total, k| add(total, mul(row[k], incident[k]))));
        let pin = incident.iter().fold(0.0, |total, v| total + norm(*v));
        let powers = outgoing.map(norm);
        // RMS V/sqrt(Z0)=a+b; |V2-V3|^2/(2Z0) is the actual ideal resistor loss.
        let resistor_loss = norm(sub(add(incident[1], outgoing[1]), add(incident[2], outgoing[2]))) / 2.0;
        let residual = pin - powers.iter().fold(0.0, |a, b| a + b) - resistor_loss;
        let row = obj([
            ("id", id.into()),
            ("incident_waves_sqrt_W", Value::Array(incident.iter().map(|v| value(*v)).collect())),
            ("outgoing_waves_sqrt_W", Value::Array(outgoing.iter().map(|v| value(*v)).collect())),
            ("incident_power_W", num(pin)),
            ("outgoing_power_W", Value::Array(powers.iter().map(|p| num(*p)).collect())),
            ("isolation_resistor_power_W", num(resistor_loss)),
            ("power_balance_residual_W", num(residual)),
        ]);
        (residual, row)
    };
    let unit = |j: usize| [0, 1, 2].map(|k| z(if k == j { 1.0 } else { 0.0 }, 0.0));
    let cases = [
        excitation("port_1", unit(0)),
        excitation("port_2", unit(1)),
        excitation("port_3", unit(2)),
        excitation("outputs_even", [ZERO, z(FRAC_1_SQRT_2, 0.0), z(FRAC_1_SQRT_2, 0.0)]),
        excitation("outputs_odd", [ZERO, z(FRAC_1_SQRT_2, 0.0), z(-FRAC_1_SQRT_2, 0.0)]),
    ];
    let odd_absorption = 1.0 - norm(soo);
    let tolerance = 1e-12;
    let max_residual = cases.iter().fold(f64::NEG_INFINITY, |m, (r, _)| js_max(m, r.abs()));
    if max_residual > tolerance || odd_absorption < -tolerance || odd_absorption > 1.0 + tolerance {
        return Err("Ideal Wilkinson arithmetic consistency failed".into());
    }
    let matrix_value = Value::Array(
        matrix
            .iter()
            .map(|row| Value::Array(row.iter().map(|v| value(*v)).collect()))
            .collect(),
    );
    let branch = |id: &str, to: &str| {
        obj([
            ("id", id.into()),
            ("from", "P1".into()),
            ("to", to.into()),
            ("reference_node", "0".into()),
            ("characteristic_impedance_ohm", num(branch_z)),
            ("electrical_length_rad", num(theta)),
            ("design_electrical_length_rad", num(PI / 2.0)),
        ])
    };
    let port = |id: f64, node: &str, role: &str| obj([("id", num(id)), ("node", node.into()), ("role", role.into())]);
    Ok(obj([
        ("frequency_hz", num(f_hz)),
        ("design_frequency_hz", num(design_frequency_hz)),
        ("frequency_ratio", num(ratio)),
        ("reference_impedance_ohm", num(z0_ohm)),
        ("reference_planes", "DECLARED_IDEAL_JUNCTION_AND_BRANCH_ENDS".into()),
        ("phasor", "exp_positive_jwt".into()),
        ("wave_definition", "rms_real_reference_power".into()),
        ("port_order", Value::Array(vec![num(1.0), num(2.0), num(3.0)])),
        ("matrix_convention", "b_i = sum_j S_ij a_j; rows outgoing, columns incident".into()),
        ("s_matrix", matrix_value),
        (
            "topology",
            obj([
                ("kind", "EQUAL_WILKINSON_IDEAL_DISTRIBUTED".into()),
                ("common_reference_node", "0".into()),
                (
                    "ports",
                    Value::Array(vec![
                        port(1.0, "P1", "combined"),
                        port(2.0, "P2", "output"),
                        port(3.0, "P3", "output"),
                    ]),
                ),
                ("branches", Value::Array(vec![branch("TL12", "P2"), branch("TL13", "P3")])),
                (
                    "isolation_resistor",
                    obj([
                        ("id", "R23".into()),
                        ("from", "P2".into()),
                        ("to", "P3".into()),
                        ("resistance_ohm", num(resistance)),
                    ]),
                ),
                ("propagation", "IDENTICAL_LOSSLESS_NONDISPERSIVE_LINES".into()),
                ("physical_length_m", Value::Null),
            ]),
        ),
        ("excitation_cases", Value::Array(cases.into_iter().map(|(_, row)| row).collect())),
        (
            "power_scope",
            "One watt total incident normalization, other source ports matched; coherent output modes separately specified. Not a power rating.".into(),
        ),
        (
            "passivity",
            obj([
                ("status", "CONSISTENT_WITH_PASSIVE_IDEAL_TOPOLOGY".into()),
                ("modal_absorption_eigenvalues", Value::Array(vec![num(0.0), num(0.0), num(odd_absorption)])),
                ("maximum_power_balance_residual_W", num(max_residual)),
                ("arithmetic_tolerance_W", num(tolerance)),
                (
                    "scope",
                    "Even subsystem lossless; odd-mode absorption is only the isolation resistor. Binary64 check, not a physical uncertainty certificate.".into(),
                ),
            ]),
        ),
        ("scope", "IDEAL_DISTRIBUTED_THREE_PORT_ANALYSIS".into()),
        ("physical_success", false.into()),
        ("circuit_export_status", "UNSUPPORTED_DISTRIBUTED_THREE_PORT_GRAPH".into()),
        ("physical_status", "UNSUPPORTED_NO_PROCESS_GENERATOR".into()),
        (
            "intermediates",
            obj([
                ("theta_rad", num(theta)),
                ("even_mode_denominator", value(den)),
                ("even_mode_s11", value(s11)),
                ("even_mode_s22", value(see)),
                ("even_mode_s12", value(s1e)),
                ("odd_mode_reflection", value(soo)),
                (
                    "source_locator",
                    "SYSTEM_CODESIGN_HANDBOOK chapter06 / SC29; Jim Stiles KU EECS723 Wilkinson Divider Even and Odd Mode Analysis (2009), pp1–14".into(),
                ),
                (
                    "derivation",
                    "Even ABCD = [c/sqrt(2), jZ0*s; j*s/Z0, sqrt(2)*c]; odd reflection = -c/(c+j2sqrt(2)*s); transform orthonormal output modes back to ports2/3.".into(),
                ),
            ]),
        ),
    ]))
}

pub struct LineInput {
    pub z0: f64,
    pub load_re: f64,
    pub load_im: f64,
    pub length_m: f64,
    pub epsilon_eff: f64,
    pub f_hz: f64,
    pub source_r: f64,
}
pub fn line(input: &LineInput) -> Result<Value, String> {
    let LineInput { z0, load_re, load_im, length_m, epsilon_eff, f_hz, source_r } = *input;
    positive(z0, "line impedance")?;
    positive(load_re, "load resistance")?;
    finite(load_im, "load reactance")?;
    positive(epsilon_eff, "effective permittivity")?;
    positive(f_hz, "frequency")?;
    positive(source_r, "source resistance")?;
    finite(length_m, "length")?;
    if length_m < 0.0 {
        return Err("Length cannot be negative".into());
    }
    let beta = 2.0 * PI * f_hz * epsilon_eff.sqrt() / C0;
    let theta = beta * length_m;
    let (co, si) = (theta.cos(), theta.sin());
    let load = z(load_re, load_im);
    let m = [z(co, 0.0), z(0.0, z0 * si), z(0.0, si / z0), z(co, 0.0)];
    let zi = div(add(mul(m[0], load), m[1]), add(mul(m[2], load), m[3]))?;
    let gamma = div(sub(zi, z(source_r, 0.0)), add(zi, z(source_r, 0.0)))?;
    let reflection = abs(gamma);
    Ok(obj([
        ("inputZ", value(zi)),
        ("gamma", value(gamma)),
        ("reflectionDb", if reflection == 0.0 { Value::Null } else { num(20.0 * reflection.log10()) }),
        ("phaseDeg", num(theta * 180.0 / PI)),
        ("delaySeconds", num(length_m * epsilon_eff.sqrt() / C0)),
        ("guidedWavelengthM", num(C0 / (f_hz * epsilon_eff.sqrt()))),
        ("scope", "LOSSLESS_ASSUMED_EFFECTIVE_PERMITTIVITY".into()),
        ("physical_success", false.into()),
    ]))
}
/// Returns the resonance and its result object.
pub fn resonator(l: f64, c: f64) -> Result<(f64, Value), String> {
    positive(l, "inductance")?;
    positive(c, "capacitance")?;
    let f = 1.0 / (2.0 * PI * (l * c).sqrt());
    Ok((f, obj([("fHz", num(f)), ("scope", "IDEAL_LC_RESONANCE".into()), ("physical_success", false.into())])))
}
