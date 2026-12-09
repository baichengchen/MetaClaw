//! Original ideal isotropic signed array factor. This is analytical preview,
//! not calibrated RF, physical field, power or fabrication evidence.
use crate::{
    Error, Result, design, products, project,
    records::{closed, has_errors, number, rows, s},
};
use serde_json::{Value, json};
use std::f64::consts::{FRAC_PI_2, PI, TAU};
#[derive(Clone, Copy, Default)]
struct C {
    re: f64,
    im: f64,
}
impl C {
    fn phase(x: f64) -> Self {
        Self {
            re: x.cos(),
            im: x.sin(),
        }
    }
    fn add(self, b: Self) -> Self {
        Self {
            re: self.re + b.re,
            im: self.im + b.im,
        }
    }
    fn scale(self, a: f64) -> Self {
        Self {
            re: self.re * a,
            im: self.im * a,
        }
    }
    fn power(self) -> f64 {
        self.re.hypot(self.im).powi(2)
    }
    fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
}
struct Settings {
    frequency: f64,
    theta: f64,
    phi: f64,
    request_id: Value,
    half: f64,
    nt: usize,
    np: usize,
    cuts: bool,
}
fn stop(cancel: &dyn Fn() -> bool) -> Result<()> {
    if cancel() {
        Err(Error::new(
            "CANCELLED",
            "Analytical calculation cancelled",
            "",
        ))
    } else {
        Ok(())
    }
}
fn direction(t: f64, p: f64) -> [f64; 3] {
    let st = t.sin();
    [st * p.cos(), st * p.sin(), t.cos()]
}
fn separation(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
        .clamp(-1.0, 1.0)
        .acos()
}
fn phase_bits(v: &Value, path: &str) -> Result<Vec<u8>> {
    let bs = v.as_array().filter(|a| a.len() == 16).ok_or_else(|| {
        Error::new(
            "INVALID_PHASE_WORD",
            "exactly sixteen bits are required",
            path,
        )
    })?;
    bs.iter()
        .enumerate()
        .map(|(i, b)| {
            b.as_u64()
                .filter(|v| *v <= 1)
                .map(|v| v as u8)
                .ok_or_else(|| {
                    Error::new(
                        "INVALID_PHASE_WORD",
                        "each bit is the integer 0 or 1",
                        format!("{path}[{i}]"),
                    )
                })
        })
        .collect()
}
fn bits_from_word(v: &Value, path: &str) -> Result<Vec<u8>> {
    let word = v.as_u64().filter(|w| *w < 65536).ok_or_else(|| {
        Error::new(
            "INVALID_PHASE_WORD",
            "register word must be an integer 0..65535",
            path,
        )
    })?;
    Ok((0..16).map(|i| ((word >> i) & 1) as u8).collect())
}
fn word(bits: &[u8]) -> u64 {
    bits.iter()
        .enumerate()
        .fold(0, |a, (i, b)| a | ((*b as u64) << i))
}
fn settings(request: &Value, spec: &Value, search: bool) -> Result<Settings> {
    let mut optional = vec![
        "frequency_hz",
        "target",
        "beam_request_id",
        "sector_half_angle_rad",
        "grid",
        "include_cuts",
    ];
    optional.extend(if search {
        vec!["method"]
    } else {
        vec!["phase_bits", "register_word"]
    });
    closed(request, "request", &[], &optional)?;
    let (t, p, request_id) = if request.get("beam_request_id").is_some() {
        let b = rows(&spec["beam_requests"])
            .iter()
            .find(|b| b["id"] == request["beam_request_id"])
            .ok_or_else(|| {
                Error::new(
                    "UNKNOWN_REFERENCE",
                    "beam request is not declared in the system spec",
                    "request.beam_request_id",
                )
            })?;
        if request.get("target").is_some() {
            return Err(Error::new(
                "UNKNOWN_FIELD",
                "give either target or beam_request_id",
                "request",
            ));
        }
        (
            number(&b["theta_rad"], "theta_rad")?,
            number(&b["phi_rad"], "phi_rad")?,
            b["id"].clone(),
        )
    } else {
        let target = request.get("target").ok_or_else(|| {
            Error::new(
                "MISSING_FIELD",
                "target or beam_request_id is required",
                "request",
            )
        })?;
        closed(target, "request.target", &["theta_rad", "phi_rad"], &[])?;
        let t = number(&target["theta_rad"], "request.target.theta_rad")?;
        let p = number(&target["phi_rad"], "request.target.phi_rad")?;
        if !(0.0..=FRAC_PI_2).contains(&t) {
            return Err(Error::new(
                "OUT_OF_DOMAIN",
                "target theta must lie in the forward hemisphere [0, pi/2]",
                "request.target.theta_rad",
            ));
        }
        (t, p.rem_euclid(TAU), Value::Null)
    };
    let empty = json!({});
    let grid = request.get("grid").unwrap_or(&empty);
    closed(grid, "request.grid", &[], &["theta_count", "phi_count"])?;
    let cuts = request
        .get("include_cuts")
        .unwrap_or(&Value::Bool(true))
        .as_bool()
        .ok_or_else(|| {
            Error::new(
                "INVALID_TYPE",
                "include_cuts is a boolean",
                "request.include_cuts",
            )
        })?;
    let frequency = number(
        request
            .get("frequency_hz")
            .unwrap_or(&spec["frequency"]["center_hz"]),
        "frequency_hz",
    )?;
    if frequency <= 0.0 {
        return Err(Error::new(
            "OUT_OF_DOMAIN",
            "frequency must be positive",
            "frequency_hz",
        ));
    }
    let nt = grid
        .get("theta_count")
        .map(|v| v.as_u64())
        .unwrap_or(Some(91));
    let np = grid
        .get("phi_count")
        .map(|v| v.as_u64())
        .unwrap_or(Some(72));
    if nt.is_none_or(|n| !(3..=721).contains(&n)) || np.is_none_or(|n| !(4..=1440).contains(&n)) {
        return Err(Error::new(
            "OUT_OF_DOMAIN",
            "grid needs 3..721 theta and 4..1440 phi samples",
            "grid",
        ));
    }
    let half = number(
        request
            .get("sector_half_angle_rad")
            .unwrap_or(&json!(10f64.to_radians())),
        "sector_half_angle_rad",
    )?;
    if !(half > 0.0 && half <= FRAC_PI_2) {
        return Err(Error::new(
            "OUT_OF_DOMAIN",
            "sector half angle in (0, pi/2]",
            "sector_half_angle_rad",
        ));
    }
    Ok(Settings {
        frequency,
        theta: t,
        phi: p,
        request_id,
        half,
        nt: nt.unwrap() as usize,
        np: np.unwrap() as usize,
        cuts,
    })
}
fn geometry(p: &Value) -> Result<([f64; 2], Vec<[f64; 2]>)> {
    let params = design::effective_parameters(&p["design"], "master_array", None)?;
    let physical = project::generate_physical(p)?;
    let positions = rows(&physical["derived"]["aperture_element_centres_m"])
        .iter()
        .map(|v| {
            if v.as_array().is_none_or(|a| a.len() != 2) {
                return Err(Error::new(
                    "INVALID_POSITIONS",
                    "sixteen (x,y) positions required",
                    "",
                ));
            }
            Ok([number(&v[0], "positions_m")?, number(&v[1], "positions_m")?])
        })
        .collect::<Result<Vec<_>>>()?;
    if positions.len() != 16 {
        return Err(Error::new(
            "INVALID_POSITIONS",
            "sixteen (x,y) positions required",
            "",
        ));
    }
    Ok(([params["dx"], params["dy"]], positions))
}
fn phasors(positions: &[[f64; 2]], f: f64, u: [f64; 3]) -> Vec<C> {
    let k = TAU * f / 299792458.0;
    positions
        .iter()
        .map(|[x, y]| C::phase(k * (x * u[0] + y * u[1])))
        .collect()
}
fn af(bits: &[u8], positions: &[[f64; 2]], f: f64, t: f64, p: f64) -> C {
    phasors(positions, f, direction(t, p))
        .into_iter()
        .zip(bits)
        .fold(C::default(), |a, (z, b)| {
            a.add(z.scale(if *b == 0 { 1.0 } else { -1.0 }))
        })
}
fn integral(bits: &[u8], positions: &[[f64; 2]], f: f64) -> f64 {
    let k = TAU * f / 299792458.0;
    let mut total = 0.0;
    for (i, [xi, yi]) in positions.iter().enumerate() {
        for (j, [xj, yj]) in positions.iter().enumerate() {
            let x = k * (xi - xj).hypot(yi - yj);
            let sign = if bits[i] == bits[j] { 1.0 } else { -1.0 };
            total += sign * if x == 0.0 { 1.0 } else { x.sin() / x };
        }
    }
    total
}
fn metric(id: &str, value: Option<Value>, provenance: &Value, coverage: &str) -> Value {
    let valid = value.is_some();
    let mut v = json!({"metric_id":id,"value":value,"validity":if valid{"valid"}else{"unavailable"},"provenance":provenance,"coverage_ref":coverage});
    if !valid {
        v["reason_code"] = json!("NO_GRID_SAMPLE_IN_SECTOR")
    }
    v
}
fn quantity(value: f64, angle: bool) -> Value {
    json!({"value":value,"unit":if angle{"rad"}else{"1"},"quantity_kind":if angle{"angle"}else{"linear_power_ratio"}})
}
fn point(
    id: &str,
    entry: Option<(f64, f64, f64)>,
    provenance: &Value,
    coverage: &str,
    integral: f64,
) -> Value {
    match entry {
        None => {
            json!({"response":metric(id,None,provenance,coverage),"theta_rad":null,"phi_rad":null})
        }
        Some((power, t, p)) => {
            json!({"response":metric(id,Some(quantity(power/256.0,false)),provenance,coverage),"array_factor_power_gain":power/16.0,"array_factor_directivity":if integral>1e-12{Some(power/integral)}else{None},"theta_rad":t,"phi_rad":p})
        }
    }
}
fn evaluate(
    spacing: [f64; 2],
    positions: &[[f64; 2]],
    bits: &[u8],
    settings: &Settings,
    provenance: &Value,
    cancel: &dyn Fn() -> bool,
) -> Result<Value> {
    let cfg = settings;
    let target = direction(cfg.theta, cfg.phi);
    let mirrored_phi = (cfg.phi + PI).rem_euclid(TAU);
    let mirror = direction(cfg.theta, mirrored_phi);
    let mut best: [Option<(f64, f64, f64)>; 3] = [None; 3];
    for it in 0..cfg.nt {
        stop(cancel)?;
        let theta = FRAC_PI_2 * it as f64 / (cfg.nt - 1) as f64;
        for ip in 0..if it == 0 { 1 } else { cfg.np } {
            let phi = TAU * ip as f64 / cfg.np as f64;
            let power = af(bits, positions, cfg.frequency, theta, phi).power();
            let u = direction(theta, phi);
            for (i, centre) in [None, Some(target), Some(mirror)].into_iter().enumerate() {
                if centre.is_some_and(|c| separation(u, c) > cfg.half) {
                    continue;
                }
                if best[i].is_none_or(|b| power > b.0 + 1e-12 * 256.0) {
                    best[i] = Some((power, theta, phi));
                }
            }
        }
    }
    let integral = integral(bits, positions, cfg.frequency);
    let actual = af(bits, positions, cfg.frequency, cfg.theta, cfg.phi);
    let reflected = af(bits, positions, cfg.frequency, cfg.theta, mirrored_phi);
    let mut requested = point(
        "requested_direction_response",
        Some((actual.power(), cfg.theta, cfg.phi)),
        provenance,
        "exact_direction",
        integral,
    );
    requested["array_factor"] = json!({"re":actual.re,"im":actual.im});
    let mut mirrored = point(
        "mirrored_direction_response",
        Some((reflected.power(), cfg.theta, mirrored_phi)),
        provenance,
        "exact_direction",
        integral,
    );
    mirrored["array_factor"] = json!({"re":reflected.re,"im":reflected.im});
    let pointing = metric(
        "requested_sector_pointing_error",
        best[1].map(|(_, t, p)| quantity(separation(target, direction(t, p)), true)),
        provenance,
        "forward_hemisphere_grid",
    );
    let word = word(bits);
    let mut result = json!({
 "schema":"metahz.rfdesign-analytical-beam/v1","evidence_domain":"analytical","physical_rf_evidence":false,"label":"Ideal analytical array-factor preview (not physical RF)",
 "model":{"element":"isotropic_identical_ideal","weights":"equal_magnitude_ideal_sign","omits":["element pattern and polarization","mutual coupling and active reflection","characterized phase-cell response (actual phase and loss of each state)","amplifier gain, compression and bias","distribution loss and path-length imbalance","conductor, dielectric and substrate loss","finite ground and die/package edges"],"statement":"Ideal array factor. Not a field result and not physical RF evidence; the multiplication by +1/-1 does not represent a designed switch."},
 "radiation_scope":"not_a_field_bundle","conventions":{"phasor":"exp_positive_jwt","outgoing_wave":"exp_negative_jkr","array_factor_phase":"exp_positive_jk_r_dot_u","steering_seed_phase":"exp_negative_jk_r_dot_u_target","theta":"polar_from_+z","phi":"azimuth_from_+x_toward_+y","channel_index":"i=4*r+c","register_word":"sum(bits[i] << i)"},
 "frequency_hz":cfg.frequency,"spacing_m":spacing,"phase_bits":bits,"register_word":word,"register_word_hex":format!("0x{word:04X}"),
 "weights":bits.iter().enumerate().map(|(i,b)|json!({"channel_id":format!("ch_{i:02}"),"bit":b,"ideal_sign":if *b==0{1.0}else{-1.0},"nominal_phase_rad":if *b==0{0.0}else{PI},"position_m":positions[i]})).collect::<Vec<_>>(),
 "weights_note":"nominal labels of an ideal state; characterized phase and loss do not exist yet",
 "requested":{"theta_rad":cfg.theta,"phi_rad":cfg.phi,"mirrored_theta_rad":cfg.theta,"mirrored_phi_rad":mirrored_phi,"sector_half_angle_rad":cfg.half,"sectors_overlap":separation(target,mirror)<2.0*cfg.half},
 "normalization":{"response":"|AF|^2 / N^2 with AF = sum_i s_i exp(+j k r_i.u); 1 means all sixteen ideal elements add in phase","array_factor_power_gain":"|AF|^2 / N: relative to one isotropic element carrying the same total incident power (maximum N = 16)","array_factor_directivity":"|AF|^2 / sum_ij s_i s_j sinc(k r_ij): directivity of the ideal isotropic-element array factor only","not_reported":["EIRP","realized gain","radiation efficiency","absolute field"]},"isotropic_power_integral":integral,
 "metrics":{"requested_direction":requested,"mirrored_direction":mirrored,"requested_sector_peak":point("requested_sector_peak",best[1],provenance,"forward_hemisphere_grid",integral),"mirrored_sector_peak":point("mirrored_sector_peak",best[2],provenance,"forward_hemisphere_grid",integral),"global_peak":point("global_peak",best[0],provenance,"forward_hemisphere_grid",integral),"requested_sector_pointing_error":pointing,"conjugate_pair":{"expected":true,"relation":"|AF(-ux,-uy)| = |AF(ux,uy)| for real signed weights","magnitude_residual":(actual.abs()-reflected.abs()).abs(),"note":"the mirrored lobe is an architecture property and is always reported"}},
 "domain":{"coverage":"forward hemisphere 0 <= theta <= pi/2, all phi","theta_count":cfg.nt,"phi_count":cfg.np,"theta_step_rad":FRAC_PI_2/(cfg.nt-1)as f64,"phi_step_rad":TAU/cfg.np as f64,"phi_wraps":true,"duplicate_phi_endpoint_retained":false,"pole_sampled_once":true,"back_hemisphere":"the ideal planar array factor is even in uz; it says nothing about physical back radiation","peak_resolution_note":"peaks are grid maxima; angular resolution is one grid step"},"provenance":provenance});
    if cfg.cuts {
        let mut cuts = vec![];
        for (name, phi) in [
            ("x_cut", 0.0),
            ("y_cut", FRAC_PI_2),
            ("target_phi_cut", cfg.phi),
        ] {
            stop(cancel)?;
            let samples = (0..181)
                .map(|i| {
                    let signed = -FRAC_PI_2 + PI * i as f64 / 180.0;
                    let (t, p) = if signed >= 0.0 {
                        (signed, phi)
                    } else {
                        (-signed, (phi + PI).rem_euclid(TAU))
                    };
                    af(bits, positions, cfg.frequency, t, p).power() / 256.0
                })
                .collect::<Vec<_>>();
            cuts.push(json!({"id":name,"phi_rad":phi,"signed_theta_start_rad":-FRAC_PI_2,"signed_theta_step_rad":PI/180.0,"count":181,"quantity":"response = |AF|^2 / N^2 (linear, ideal array factor)","response":samples}));
        }
        result["cuts"] = json!(cuts);
    }
    Ok(result)
}
fn validate_project(p: &Value) -> Result<()> {
    if has_errors(&project::validate_project(p)) {
        Err(Error::new(
            "INVALID_PROJECT",
            "the project document is invalid",
            "project",
        ))
    } else {
        Ok(())
    }
}
pub fn evaluate_beam_analytical(p: &Value, r: &Value) -> Result<Value> {
    evaluate_beam_analytical_with_cancel(p, r, &|| false)
}
pub fn evaluate_beam_analytical_with_cancel(
    p: &Value,
    r: &Value,
    cancel: &dyn Fn() -> bool,
) -> Result<Value> {
    validate_project(p)?;
    let cfg = settings(r, &p["system_spec"], false)?;
    stop(cancel)?;
    let (bs, source) = if r.get("phase_bits").is_some_and(|v| !v.is_null()) {
        if r.get("register_word").is_some() {
            return Err(Error::new(
                "UNKNOWN_FIELD",
                "give phase_bits or register_word, not both",
                "request",
            ));
        }
        (
            phase_bits(&r["phase_bits"], "request.phase_bits")?,
            "request",
        )
    } else if let Some(word) = r.get("register_word") {
        (bits_from_word(word, "request.register_word")?, "request")
    } else {
        (
            phase_bits(&p["operating_state"]["phase_bits"], "phase_bits")?,
            "project_operating_state",
        )
    };
    let (spacing, positions) = geometry(p)?;
    let mut out = evaluate(
        spacing,
        &positions,
        &bs,
        &cfg,
        &products::provenance_for(p, &["analytical_beam_preview"])?,
        cancel,
    )?;
    out["beam_request_id"] = cfg.request_id;
    out["phase_bits_source"] = json!(source);
    out["matches_project_operating_state"] = json!(json!(bs) == p["operating_state"]["phase_bits"]);
    out["design_id"] = p["design_id"].clone();
    out["architecture"] = p["architecture"].clone();
    out["cannot_satisfy"] = json!(
        "any requirement whose required_evidence is device_circuit, em_extracted, integrated_cosim or measured"
    );
    Ok(out)
}
fn exhaustive(
    positions: &[[f64; 2]],
    cfg: &Settings,
    cancel: &dyn Fn() -> bool,
) -> Result<(u64, f64, usize)> {
    let ph = phasors(positions, cfg.frequency, direction(cfg.theta, cfg.phi));
    let mut signs = [1.0; 16];
    let mut total = ph.iter().fold(C::default(), |a, b| a.add(*b));
    let (mut best, mut word, mut ties) = (total.power(), 0u64, 1usize);
    for n in 1..65536u64 {
        if n % 256 == 0 {
            stop(cancel)?
        }
        let i = n.trailing_zeros() as usize;
        signs[i] = -signs[i];
        total = total.add(ph[i].scale(2.0 * signs[i]));
        let power = total.power();
        let candidate = n ^ (n >> 1);
        let tolerance = 1e-9 * best.max(1.0);
        if power > best + tolerance {
            best = power;
            word = candidate;
            ties = 1;
        } else if (power - best).abs() <= tolerance {
            ties += 1;
            word = word.min(candidate)
        }
    }
    Ok((word, best, ties))
}
fn quantized(
    positions: &[[f64; 2]],
    cfg: &Settings,
    cancel: &dyn Fn() -> bool,
) -> Result<(u64, f64)> {
    let ph = phasors(positions, cfg.frequency, direction(cfg.theta, cfg.phi));
    let mut best: Option<(f64, u64)> = None;
    for i in 0..180 {
        stop(cancel)?;
        let rotation = C::phase(PI * i as f64 / 180.0);
        let bits = ph
            .iter()
            .map(|v| {
                if v.re * rotation.re + v.im * rotation.im >= 0.0 {
                    0
                } else {
                    1
                }
            })
            .collect::<Vec<u8>>();
        let power = ph
            .iter()
            .zip(&bits)
            .fold(C::default(), |a, (v, b)| {
                a.add(v.scale(if *b == 0 { 1.0 } else { -1.0 }))
            })
            .power();
        let word = word(&bits);
        if best.is_none_or(|b| {
            power > b.0 * (1.0 + 1e-12)
                || ((power - b.0).abs() <= 1e-12 * b.0.max(1.0) && word < b.1)
        }) {
            best = Some((power, word));
        }
    }
    let (power, word) = best.unwrap();
    Ok((word, power))
}
pub fn search_binary_word_analytical(p: &Value, r: &Value) -> Result<Value> {
    search_binary_word_analytical_with_cancel(p, r, &|| false)
}
pub fn search_binary_word_analytical_with_cancel(
    p: &Value,
    r: &Value,
    cancel: &dyn Fn() -> bool,
) -> Result<Value> {
    validate_project(p)?;
    let cfg = settings(r, &p["system_spec"], true)?;
    stop(cancel)?;
    let (spacing, positions) = geometry(p)?;
    let method = r.get("method").map(s).unwrap_or("exhaustive");
    let (word, power, ties, evaluated) = match method {
        "exhaustive" => {
            let (w, p, t) = exhaustive(&positions, &cfg, cancel)?;
            (w, p, Some(t), 65536)
        }
        "quantized_seed" => {
            let (w, p) = quantized(&positions, &cfg, cancel)?;
            (w, p, None, 180)
        }
        _ => {
            return Err(Error::new(
                "UNKNOWN_ENUM",
                "method is exhaustive or quantized_seed",
                "request.method",
            ));
        }
    };
    let bits = bits_from_word(&json!(word), "word")?;
    let mut evaluation = evaluate(
        spacing,
        &positions,
        &bits,
        &cfg,
        &products::provenance_for(p, &["analytical_beam_preview"])?,
        cancel,
    )?;
    evaluation["phase_bits_source"] = json!("analytical_search");
    evaluation["matches_project_operating_state"] =
        json!(json!(bits) == p["operating_state"]["phase_bits"]);
    Ok(
        json!({"schema":"metahz.rfdesign-analytical-word-search/v1","evidence_domain":"analytical","physical_rf_evidence":false,"label":"Ideal analytical word search (not a calibrated codebook entry)","method":method,"candidates_evaluated":evaluated,"objective":"maximize |AF(u_target)|^2 of the ideal isotropic array factor","tie_count":ties,"tie_note":"a word and its bitwise complement are equivalent; ties resolve to the smallest word","beam_request_id":cfg.request_id,"selected":{"phase_bits":bits,"register_word":word,"register_word_hex":format!("0x{word:04X}"),"objective_response":power/256.0},"applies_to_project":false,"apply_with":{"op":"set_phase_word","word":word},"evaluation":evaluation}),
    )
}
