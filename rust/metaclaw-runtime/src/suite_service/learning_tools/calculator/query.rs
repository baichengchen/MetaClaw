//! Original explicit grounded-CPW grammar. Missing dimensions remain missing.
//! Phrasings the two original ids can express keep their original dispatch;
//! `extended` takes only queries that name something they cannot.
use super::*;
fn word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}
fn number(s: &str) -> Option<(f64, &str)> {
    let s = s.trim_start();
    let len = s
        .char_indices()
        .take_while(|(_, c)| c.is_ascii_digit() || "+-.eE".contains(*c))
        .last()
        .map(|(i, c)| i + c.len_utf8())?;
    let value = s[..len].parse::<f64>().ok().filter(|x| x.is_finite())?;
    Some((value, &s[len..]))
}
fn after_alias<'a>(q: &'a str, aliases: &[&str]) -> Vec<&'a str> {
    let mut rows = Vec::new();
    for alias in aliases {
        for (i, _) in q.match_indices(alias) {
            let end = i + alias.len();
            if q[..i].chars().next_back().is_some_and(word)
                || q[end..].chars().next().is_some_and(word)
            {
                continue;
            }
            let rest = q[end..]
                .trim_start()
                .trim_start_matches(['=', ':'])
                .trim_start();
            rows.push((i, rest));
        }
    }
    rows.sort_by_key(|v| v.0);
    rows.into_iter().map(|v| v.1).collect()
}
pub fn parse(query: &str) -> Option<Result<Value>> {
    let q = query.to_lowercase().replace('ε', "eps").replace('ω', "ohm");
    if !q.contains("coplanar") && after_alias(&q, &["gcpw", "cpwg", "cpw"]).is_empty() {
        return None;
    }
    if let Some(result) = extended(&q) {
        return Some(result);
    }
    let mut values = json!({});
    for (key, aliases) in [
        ("width_mm", &["width", "trace", "strip", "w"][..]),
        ("gap_mm", &["gap", "spacing", "s"][..]),
        ("height_mm", &["height", "thickness", "substrate", "h"][..]),
    ] {
        for tail in after_alias(&q, aliases) {
            if let Some((v, rest)) = number(tail) {
                let rest = rest.trim_start();
                if let Some((_, scale)) = [
                    ("mm", 1.),
                    ("mil", 0.0254),
                    ("um", 0.001),
                    ("µm", 0.001),
                    ("m", 1000.),
                ]
                .into_iter()
                .find(|(u, _)| {
                    rest.strip_prefix(u)
                        .is_some_and(|s| !s.chars().next().is_some_and(word))
                }) {
                    values[key] = json!(v * scale);
                    break;
                }
            }
        }
    }
    for tail in after_alias(&q, &["er", "epsr", "eps_r", "epsilon_r", "permittivity"]) {
        if let Some((v, _)) = number(tail) {
            values["eps_r"] = json!(v);
            break;
        }
    }
    let mut solve = None;
    for tail in after_alias(&q, &["solve", "synthesize", "find"]) {
        let tail = tail.strip_prefix("for ").unwrap_or(tail).trim_start();
        for dim in ["width", "gap"] {
            if tail
                .strip_prefix(dim)
                .is_some_and(|s| !s.chars().next().is_some_and(word))
            {
                solve = Some(dim);
                break;
            }
        }
        if solve.is_some() {
            break;
        }
    }
    let mut target = None;
    for (i, ch) in q.char_indices() {
        if !(ch.is_ascii_digit() || "+-.".contains(ch)) {
            continue;
        }
        if let Some((v, rest)) = number(&q[i..]) {
            let rest = rest.trim_start();
            if ["ohms", "ohm"].iter().any(|u| {
                rest.strip_prefix(u)
                    .is_some_and(|s| !s.chars().next().is_some_and(word))
            }) {
                target = Some(v);
                break;
            }
        }
    }
    let mut needed = vec![
        "height_mm",
        "eps_r",
        if solve == Some("width") {
            "gap_mm"
        } else {
            "width_mm"
        },
    ];
    if solve.is_none() {
        needed.push("gap_mm");
    }
    let mut missing: Vec<_> = needed
        .into_iter()
        .filter(|k| values.get(*k).is_none())
        .collect();
    if solve.is_some() && target.is_none() {
        missing.push("target_ohm");
    }
    if !missing.is_empty() {
        return Some(Ok(
            json!({"calculator":"grounded_coplanar_waveguide","status":"needs_input","message":format!("Please provide {}. Dimensions need explicit units.",missing.join(", ")),"missing_inputs":missing,"provided_inputs":values,"example":"GCPW width=1.5mm gap=0.3mm height=1.6mm er=4.4"}),
        ));
    }
    let id = if let Some(solve) = solve {
        values["solve_for"] = json!(solve);
        values["target_ohm"] = json!(target.unwrap());
        values["minimum_mm"] = json!(0.001);
        values["maximum_mm"] = json!(100.);
        "grounded_coplanar_synthesis"
    } else {
        "grounded_coplanar_waveguide"
    };
    Some(lines::calculate(id, &values))
}

const LENGTH_UNITS: [(&str, f64); 5] = [
    ("mm", 1.),
    ("mil", 0.0254),
    ("um", 0.001),
    ("µm", 0.001),
    ("m", 1000.),
];
/// The number after the first alias occurrence that carries one of `units`,
/// scaled by that unit.
fn quantity(q: &str, aliases: &[&str], units: &[(&str, f64)]) -> Option<f64> {
    after_alias(q, aliases).into_iter().find_map(|tail| {
        let (value, rest) = number(tail)?;
        let rest = rest.trim_start();
        units
            .iter()
            .find(|(unit, _)| {
                rest.strip_prefix(unit)
                    .is_some_and(|s| !s.chars().next().is_some_and(word))
            })
            .map(|(_, scale)| value * scale)
    })
}
/// The first number anywhere that is directly followed by one of `units`.
fn bare_quantity(q: &str, units: &[(&str, f64)]) -> Option<f64> {
    q.char_indices()
        .filter(|(i, c)| {
            (c.is_ascii_digit() || "+-.".contains(*c))
                && !q[..*i]
                    .chars()
                    .next_back()
                    .is_some_and(|p| word(p) || p == '.')
        })
        .find_map(|(i, _)| {
            let (value, rest) = number(&q[i..])?;
            let rest = rest.trim_start();
            units
                .iter()
                .find(|(unit, _)| {
                    rest.strip_prefix(unit)
                        .is_some_and(|s| !s.chars().next().is_some_and(word))
                })
                .map(|(_, scale)| value * scale)
        })
}
/// Coplanar queries that the two original grounded ids cannot express: an
/// ungrounded structure, metal thickness, frequency, loss tangent or a finite
/// lateral ground width. Returns `None` for every other query, which then
/// follows the original grammar unchanged.
fn extended(q: &str) -> Option<Result<Value>> {
    let ungrounded = !after_alias(
        q,
        &["ungrounded", "conventional", "no ground", "without ground"],
    )
    .is_empty();
    let grounded = !after_alias(q, &["grounded", "gcpw", "cpwg"]).is_empty();
    // Phrases whose words would otherwise be read as the trace width or the
    // substrate height by the dimension aliases.
    let mut q = q.to_owned();
    for (phrase, token) in [
        ("ground width", "wg"),
        ("ground_width", "wg"),
        ("metal thickness", "metal"),
        ("copper thickness", "metal"),
        ("conductor thickness", "metal"),
        ("loss tangent", "tand"),
        ("tan delta", "tand"),
        ("tan_delta", "tand"),
    ] {
        q = q.replace(phrase, token);
    }
    let q = q.as_str();
    let thickness = quantity(q, &["metal", "copper", "t"], &LENGTH_UNITS);
    let frequency_units = [("ghz", 1.), ("mhz", 1e-3), ("khz", 1e-6), ("hz", 1e-9)];
    let frequency = quantity(q, &["frequency", "freq", "f"], &frequency_units)
        .or_else(|| bare_quantity(q, &frequency_units[..3]));
    let tan_delta = after_alias(q, &["tand"])
        .into_iter()
        .find_map(|tail| number(tail).map(|v| v.0));
    let ground_width = quantity(q, &["wg"], &LENGTH_UNITS);
    if !ungrounded
        && thickness.is_none()
        && frequency.is_none()
        && tan_delta.is_none()
        && ground_width.is_none()
    {
        return None;
    }
    let mut values = json!({});
    if ungrounded != grounded {
        values["structure"] = json!(if grounded { "gcpw" } else { "cpw" });
    }
    for (key, aliases) in [
        ("width_mm", &["width", "trace", "strip", "w"][..]),
        ("gap_mm", &["gap", "spacing", "s"][..]),
        ("height_mm", &["height", "thickness", "substrate", "h"][..]),
    ] {
        if let Some(v) = quantity(q, aliases, &LENGTH_UNITS) {
            values[key] = json!(v);
        }
    }
    for tail in after_alias(q, &["er", "epsr", "eps_r", "epsilon_r", "permittivity"]) {
        if let Some((v, _)) = number(tail) {
            values["eps_r"] = json!(v);
            break;
        }
    }
    for (key, value) in [
        ("t_mm", thickness),
        ("ground_width_mm", ground_width),
        ("freq_ghz", frequency),
        ("tan_delta", tan_delta),
    ] {
        if let Some(v) = value {
            values[key] = json!(v);
        }
    }
    let solve = after_alias(q, &["solve", "synthesize", "find"])
        .into_iter()
        .find_map(|tail| {
            let tail = tail.strip_prefix("for ").unwrap_or(tail).trim_start();
            ["width", "gap"].into_iter().find(|dim| {
                tail.strip_prefix(dim)
                    .is_some_and(|s| !s.chars().next().is_some_and(word))
            })
        });
    let target = bare_quantity(q, &[("ohms", 1.), ("ohm", 1.)]);
    let mut needed = vec!["structure", "height_mm", "eps_r"];
    match solve {
        Some("width") => needed.push("gap_mm"),
        Some(_) => needed.push("width_mm"),
        None => needed.extend(["width_mm", "gap_mm"]),
    }
    if tan_delta.is_some() {
        needed.push("freq_ghz");
    }
    let mut missing: Vec<_> = needed
        .into_iter()
        .filter(|k| values.get(*k).is_none())
        .collect();
    if solve.is_some() && target.is_none() {
        missing.push("target_ohm");
    }
    let id = if solve.is_some() {
        coplanar::SYNTHESIS
    } else {
        coplanar::ANALYSIS
    };
    if !missing.is_empty() {
        let structure = if missing.contains(&"structure") {
            " Say whether there is a ground plane underneath: grounded (gcpw) or ungrounded (cpw)."
        } else {
            ""
        };
        return Some(Ok(
            json!({"calculator":id,"status":"needs_input","message":format!("Please provide {}.{structure} Dimensions and frequency need explicit units.",missing.join(", ")),"missing_inputs":missing,"provided_inputs":values,"example":"grounded CPW width=1mm gap=0.3mm height=1.6mm er=4.4 metal=35um f=5GHz tand=0.02"}),
        ));
    }
    values["t_mm"] = json!(thickness.unwrap_or(0.));
    values["roughness_um"] = json!(0.);
    if let Some(solve) = solve {
        values["solve_for"] = json!(solve);
        values["target_ohm"] = json!(target.unwrap());
        values["minimum_mm"] = json!(0.001);
        values["maximum_mm"] = json!(100.);
    }
    Some(coplanar::calculate(id, &values))
}

#[cfg(test)]
mod tests {
    use super::*;
    const ORIGINAL: [&str; 5] = [
        "GCPW width=1.5mm gap=0.3mm height=1.6mm er=4.4",
        "CPWG find width 50ohm gap 300um height 1.6mm eps_r 4.4",
        "CPW synthesize gap 50 ohms width=1.5mm height=1.6mm er=4.4",
        "GCPW width=1.5 gap=.3mm er=4.4",
        "GCPW width=60mil spacing=12mil substrate=63mil er=4.4",
    ];
    fn run(query: &str) -> Value {
        parse(query).unwrap().unwrap()
    }
    fn number_at(v: &Value, pointer: &str) -> f64 {
        v.pointer(pointer).and_then(Value::as_f64).unwrap()
    }
    #[track_caller]
    fn near(actual: f64, expected: f64, relative: f64) {
        assert!(
            (actual - expected).abs() <= relative * expected.abs(),
            "{actual} against {expected}"
        );
    }
    #[test]
    fn original_phrasings_keep_the_grounded_ids_and_their_output() {
        let direct = |id: &str, params: Value| lines::calculate(id, &params).unwrap();
        let expected = [
            direct(
                "grounded_coplanar_waveguide",
                json!({"width_mm":1.5,"gap_mm":0.3,"height_mm":1.6,"eps_r":4.4}),
            ),
            direct(
                "grounded_coplanar_synthesis",
                json!({"gap_mm":300.*0.001,"height_mm":1.6,"eps_r":4.4,"solve_for":"width","target_ohm":50.,"minimum_mm":0.001,"maximum_mm":100.}),
            ),
            direct(
                "grounded_coplanar_synthesis",
                json!({"width_mm":1.5,"height_mm":1.6,"eps_r":4.4,"solve_for":"gap","target_ohm":50.,"minimum_mm":0.001,"maximum_mm":100.}),
            ),
            json!(null),
            direct(
                "grounded_coplanar_waveguide",
                json!({"width_mm":60.*0.0254,"gap_mm":12.*0.0254,"height_mm":63.*0.0254,"eps_r":4.4}),
            ),
        ];
        for (query, expected) in ORIGINAL.into_iter().zip(expected) {
            assert!(extended(&query.to_lowercase()).is_none(), "{query}");
            let result = run(query);
            assert!(
                result["calculator"]
                    .as_str()
                    .unwrap()
                    .starts_with("grounded_coplanar_"),
                "{query}"
            );
            if expected.is_null() {
                assert_eq!(result["status"], "needs_input");
                assert_eq!(result["missing_inputs"], json!(["height_mm", "width_mm"]));
            } else {
                assert_eq!(result, expected, "{query}");
            }
        }
        near(
            number_at(&run(ORIGINAL[0]), "/Z0_ohm"),
            51.8414727652,
            2e-11,
        );
        // "thickness" alone still means the substrate height.
        assert_eq!(
            run("GCPW width=1.5mm gap=0.3mm thickness=1.6mm er=4.4"),
            run(ORIGINAL[0])
        );
        assert!(parse("microstrip width=1mm height=1.6mm er=4.4").is_none());
    }
    #[test]
    fn ungrounded_structure_routes_to_the_coplanar_kernel() {
        for query in [
            "ungrounded CPW width=1mm gap=0.3mm height=1.6mm er=4.4",
            "conventional coplanar waveguide w=1mm s=0.3mm h=1.6mm er=4.4",
            "CPW with no ground plane: trace 1mm, spacing 300um, substrate 1.6mm, permittivity 4.4",
            "coplanar without ground underneath width 1mm gap 0.3mm thickness 1.6mm epsilon_r 4.4",
        ] {
            let result = run(query);
            assert_eq!(result["calculator"], "coplanar_waveguide", "{query}");
            assert_eq!(result["structure"], "cpw");
            assert_eq!(result["impedance_basis"], "zero_thickness");
            near(number_at(&result, "/Z0_ohm"), 64.29240263, 1e-9);
            assert!(result.get("frequency").is_none() && result.get("comparisons").is_none());
        }
    }
    #[test]
    fn new_quantities_route_grounded_queries_to_the_coplanar_kernel() {
        // R2 of the plan without conductor loss.
        let result =
            run("grounded cpw width 1mm gap 0.3mm substrate 1.6mm er 4.4 t=34.79um at 5 GHz");
        assert_eq!(result["calculator"], "coplanar_waveguide");
        assert_eq!(result["structure"], "gcpw");
        near(
            number_at(&result, "/Z0_zero_thickness_ohm"),
            59.97372739,
            1e-9,
        );
        near(number_at(&result, "/Z0_ohm"), 57.81537033, 1e-9);
        near(number_at(&result, "/frequency/Z0_f_ohm"), 57.68921263, 1e-9);
        near(number_at(&result, "/inputs/t_mm"), 0.03479, 1e-12);
        assert!(result.get("loss").is_none());
        // R3: finite ground, metal thickness phrase, loss tangent phrase, MHz.
        let result = run(
            "GCPW width=1mm gap=0.3mm height=1.6mm er=4.4 ground width=2mm metal thickness=34.79um frequency=5000MHz loss tangent 0.02",
        );
        near(number_at(&result, "/Z0_ohm"), 59.03234648, 1e-9);
        near(
            number_at(&result, "/finite_ground/ground_width_mm"),
            2.,
            1e-12,
        );
        near(
            number_at(&result, "/loss/dielectric_db_per_mm") * 25.4,
            0.3009307111,
            1e-9,
        );
        near(number_at(&result, "/inputs/height_mm"), 1.6, 1e-15);
        // The same through the short aliases.
        let short = run("cpwg w=1mm s=0.3mm h=1.6mm er=4.4 wg=2mm copper 34.79um f=5GHz tand=0.02");
        near(
            number_at(&short, "/Z0_ohm"),
            number_at(&result, "/Z0_ohm"),
            1e-13,
        );
        near(
            number_at(&short, "/loss/dielectric_db_per_mm"),
            number_at(&result, "/loss/dielectric_db_per_mm"),
            1e-13,
        );
        // Substrate thickness and metal thickness in one query.
        let both = run(
            "ungrounded cpw width=1mm gap=0.3mm thickness=1.6mm er=4.4 metal thickness 34.79um 5GHz tan delta 0.02",
        );
        near(number_at(&both, "/Z0_ohm"), 58.02943491, 1e-9);
        near(number_at(&both, "/frequency/Z0_f_ohm"), 57.88832555, 1e-9);
        near(
            number_at(&both, "/loss/dielectric_db_per_mm") * 25.4,
            0.2846011699,
            1e-9,
        );
    }
    #[test]
    fn structure_is_asked_for_and_never_assumed() {
        for query in [
            "cpw width=1mm gap=0.3mm height=1.6mm er=4.4 f=5GHz",
            "coplanar waveguide width=1mm gap=0.3mm height=1.6mm er=4.4 t=35um",
            "cpw width=1mm gap=0.3mm height=1.6mm er=4.4 tand=0.02 f=5GHz",
            "coplanar width=1mm gap=0.3mm height=1.6mm er=4.4 ground width=2mm",
            "grounded or ungrounded cpw width=1mm gap=0.3mm height=1.6mm er=4.4",
        ] {
            let result = run(query);
            assert_eq!(result["status"], "needs_input", "{query}");
            assert_eq!(result["calculator"], "coplanar_waveguide");
            assert_eq!(result["missing_inputs"], json!(["structure"]));
            assert!(
                result["message"]
                    .as_str()
                    .unwrap()
                    .contains("ground plane underneath")
            );
            assert!(result["provided_inputs"].get("structure").is_none());
            near(number_at(&result, "/provided_inputs/width_mm"), 1., 1e-15);
        }
        // Without a new quantity the bare words keep the original grounded id.
        let result = run("cpw width=1mm gap=0.3mm height=1.6mm er=4.4");
        assert_eq!(result["calculator"], "grounded_coplanar_waveguide");
        // Missing dimensions and a loss tangent without a frequency are asked for.
        let result = run("ungrounded cpw width=1mm er=4.4 tand=0.02");
        assert_eq!(
            result["missing_inputs"],
            json!(["height_mm", "gap_mm", "freq_ghz"])
        );
        // A bare number is not a dimension.
        let result = run("ungrounded cpw width=1 gap=0.3mm height=1.6mm er=4.4");
        assert_eq!(result["missing_inputs"], json!(["width_mm"]));
    }
    #[test]
    fn synthesis_queries() {
        let result = run("gcpw find width 50 ohm gap=0.3mm height=0.508mm er=3.48 copper 34.79um");
        assert_eq!(result["calculator"], "coplanar_waveguide_synthesis");
        assert_eq!(result["synthesis"]["solve_for"], "width");
        near(
            number_at(&result, "/synthesis/solution_mm"),
            0.940913537,
            1e-8,
        );
        near(number_at(&result, "/Z0_ohm"), 50., 1e-9);
        let result = run("ungrounded cpw solve for gap 75ohms width=1.2mm h=1.6mm er=4.4");
        assert_eq!(result["calculator"], "coplanar_waveguide_synthesis");
        assert_eq!(result["structure"], "cpw");
        assert_eq!(result["synthesis"]["solve_for"], "gap");
        near(number_at(&result, "/Z0_ohm"), 75., 1e-9);
        let result = run("ungrounded cpw synthesize width gap=0.3mm h=1.6mm er=4.4");
        assert_eq!(result["status"], "needs_input");
        assert_eq!(result["calculator"], "coplanar_waveguide_synthesis");
        assert_eq!(result["missing_inputs"], json!(["target_ohm"]));
        // An unreachable target is an error, not a clipped answer.
        assert!(
            parse("ungrounded cpw find width 5000 ohm gap=0.3mm h=1.6mm er=4.4")
                .unwrap()
                .is_err()
        );
    }
}
