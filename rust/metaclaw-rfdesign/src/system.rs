use crate::{records::*, units::validate_quantity};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::f64::consts::PI;

fn require(ok: bool, code: &str, msg: &str, path: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(Error::new(code, msg, path))
    }
}
fn interval(v: &Value, path: &str) -> Result<[f64; 2]> {
    require(
        v.is_array() && rows(v).len() == 2,
        "INVALID_TYPE",
        "interval is [low, high]",
        path,
    )?;
    let a = number(&v[0], path)?;
    let b = number(&v[1], path)?;
    require(
        0. < a && a < b,
        "OUT_OF_DOMAIN",
        "interval endpoints must be positive and ordered",
        path,
    )?;
    Ok([a, b])
}
pub fn validate_requirement(r: &Value, p: &str) -> Result<()> {
    closed(
        r,
        p,
        &[
            "id",
            "metric",
            "comparator",
            "target",
            "scope",
            "role",
            "origin",
            "rationale",
            "required_evidence",
        ],
        &["normalization_scale", "applicability", "name"],
    )?;
    identifier(&r["id"], &format!("{p}.id"))?;
    require(
        !s(&r["metric"]).is_empty(),
        "INVALID_TYPE",
        "metric is a non-empty string",
        &format!("{p}.metric"),
    )?;
    require(
        ["le", "ge", "between", "equals"].contains(&s(&r["comparator"])),
        "UNKNOWN_COMPARATOR",
        "comparator must be le, ge, between or equals",
        &format!("{p}.comparator"),
    )?;
    require(
        ["hard_constraint", "objective", "reported_only"].contains(&s(&r["role"])),
        "UNKNOWN_ENUM",
        "unknown requirement role",
        &format!("{p}.role"),
    )?;
    require(
        ["user", "derived_budget", "provisional_engineering"].contains(&s(&r["origin"])),
        "UNKNOWN_ENUM",
        "unknown requirement origin",
        &format!("{p}.origin"),
    )?;
    let target = &r["target"];
    if r["comparator"] == "between" {
        require(
            target.is_array() && rows(target).len() == 2,
            "INVALID_TYPE",
            "between needs [low, high]",
            &format!("{p}.target"),
        )?;
        let a = validate_quantity(&target[0], &format!("{p}.target[0]"), None)?;
        let b = validate_quantity(&target[1], &format!("{p}.target[1]"), None)?;
        require(
            a["quantity_kind"] == b["quantity_kind"]
                && number(&a["value"], p)? <= number(&b["value"], p)?,
            "OUT_OF_DOMAIN",
            "between bounds must share a kind and be ordered",
            &format!("{p}.target"),
        )?;
    } else if target.is_null() {
        require(
            r["role"] == "reported_only",
            "MISSING_TARGET",
            "a null target is allowed only for a reported-only metric; a missing threshold is never zero",
            &format!("{p}.target"),
        )?;
    } else {
        validate_quantity(target, &format!("{p}.target"), None)?;
    }
    let scope = &r["scope"];
    let sp = format!("{p}.scope");
    closed(
        scope,
        &sp,
        &["statistic"],
        &[
            "frequencies_hz",
            "frequency_band_hz",
            "beam_request_ids",
            "corner_ids",
            "component_ids",
            "percentile",
            "conditions",
        ],
    )?;
    require(
        ["pointwise", "worst_case", "mean", "percentile"].contains(&s(&scope["statistic"])),
        "UNKNOWN_ENUM",
        "unknown scope statistic",
        &format!("{sp}.statistic"),
    )?;
    let band = scope
        .get("frequency_band_hz")
        .map(|v| interval(v, &format!("{sp}.frequency_band_hz")))
        .transpose()?;
    if let Some(v) = scope.get("frequencies_hz") {
        require(
            v.is_array() && !rows(v).is_empty() && rows(v).len() <= 16384,
            "INVALID_COVERAGE",
            "frequencies must be a nonempty bounded list",
            &format!("{sp}.frequencies_hz"),
        )?;
        let mut seen = vec![];
        for f in rows(v) {
            let f = number(f, &format!("{sp}.frequencies_hz"))?;
            require(
                f > 0. && !seen.contains(&f),
                "INVALID_COVERAGE",
                "frequencies must be positive and unique",
                &format!("{sp}.frequencies_hz"),
            )?;
            require(
                band.is_none_or(|[lo, hi]| f >= lo && f <= hi),
                "INVALID_COVERAGE",
                "sample frequency lies outside declared band",
                &format!("{sp}.frequencies_hz"),
            )?;
            seen.push(f);
        }
    }
    for k in ["beam_request_ids", "corner_ids", "component_ids"] {
        if let Some(v) = scope.get(k) {
            unique_strings(v, &format!("{sp}.{k}"), 16384)?;
        }
    }
    if scope["statistic"] == "percentile" {
        let n = number(&scope["percentile"], &format!("{sp}.percentile"))?;
        require(
            (0. ..=100.).contains(&n),
            "OUT_OF_DOMAIN",
            "percentile must be0..100",
            &format!("{sp}.percentile"),
        )?;
    } else {
        require(
            scope.get("percentile").is_none(),
            "UNKNOWN_FIELD",
            "percentile requires percentile statistic",
            &format!("{sp}.percentile"),
        )?;
    }
    require(
        !s(&r["rationale"]).trim().is_empty(),
        "MISSING_FIELD",
        "a requirement records its rationale",
        &format!("{p}.rationale"),
    )?;
    unique_strings(
        &r["required_evidence"],
        &format!("{p}.required_evidence"),
        16384,
    )?;
    if let Some(n) = r.get("normalization_scale") {
        require(
            number(n, &format!("{p}.normalization_scale"))? > 0.,
            "OUT_OF_DOMAIN",
            "normalization scale must be positive",
            &format!("{p}.normalization_scale"),
        )?;
    }
    Ok(())
}
fn unique_strings(v: &Value, p: &str, limit: usize) -> Result<()> {
    let mut seen = BTreeSet::new();
    require(
        v.is_array()
            && rows(v).len() <= limit
            && rows(v)
                .iter()
                .all(|v| !s(v).is_empty() && seen.insert(s(v))),
        "INVALID_COVERAGE",
        "scope identities must be unique strings",
        p,
    )
}
fn check_section(v: &Value, name: &str) -> Result<()> {
    let p = format!("system_spec.{name}");
    let r = &v[name];
    match name {
        "architecture" => {
            let a = s(r);
            require(
                ["monolithic_on_die", "single_die_aip"].contains(&a),
                "ARCHITECTURE_MISMATCH",
                "unknown architecture",
                &p,
            )?;
            require(
                ["monolithic_on_die", "single_die_aip"].contains(&s(&v["architecture_comparison"]))
                    && v["architecture_comparison"] != *r,
                "ARCHITECTURE_MISMATCH",
                "the comparison architecture is the other, separately named architecture",
                "system_spec.architecture_comparison",
            )?;
            let limits = &v["limits"];
            closed(
                limits,
                "system_spec.limits",
                &["active_die_count", "radiators_on_active_die"],
                &[],
            )?;
            require(
                limits["active_die_count"].as_u64() == Some(1),
                "ARCHITECTURE_MISMATCH",
                "exactly one active die is user-fixed",
                "system_spec.limits.active_die_count",
            )?;
            require(
                limits["radiators_on_active_die"] == json!(a == "monolithic_on_die"),
                "ARCHITECTURE_MISMATCH",
                "radiator body must match the declared architecture",
                "system_spec.limits.radiators_on_active_die",
            )?;
            require(
                v["mode"] == "transmitter_external_rf",
                "ARCHITECTURE_MISMATCH",
                "baseline is an external-RF-input transmitter",
                "system_spec.mode",
            )?;
        }
        "frequency" => {
            closed(
                r,
                &p,
                &[
                    "center_hz",
                    "intervals_hz",
                    "initial_samples_hz",
                    "band_origin",
                ],
                &["band_note"],
            )?;
            let center = number(&r["center_hz"], &format!("{p}.center_hz"))?;
            require(
                center > 0.,
                "OUT_OF_DOMAIN",
                "frequency must be positive",
                &format!("{p}.center_hz"),
            )?;
            require(
                r["intervals_hz"].is_array() && !rows(&r["intervals_hz"]).is_empty(),
                "MISSING_FIELD",
                "at least one frequency interval",
                &format!("{p}.intervals_hz"),
            )?;
            let mut bands = vec![];
            let mut previous = 0.;
            for (i, b) in rows(&r["intervals_hz"]).iter().enumerate() {
                let b = interval(b, &format!("{p}.intervals_hz[{i}]"))?;
                require(
                    b[0] >= previous,
                    "OUT_OF_DOMAIN",
                    "intervals must be ordered and disjoint",
                    &format!("{p}.intervals_hz[{i}]"),
                )?;
                previous = b[1];
                bands.push(b);
            }
            require(
                bands.iter().any(|[a, b]| center >= *a && center <= *b),
                "OUT_OF_DOMAIN",
                "center frequency lies outside the declared band",
                &format!("{p}.center_hz"),
            )?;
            require(
                r["initial_samples_hz"].is_array() && !rows(&r["initial_samples_hz"]).is_empty(),
                "MISSING_FIELD",
                "a band needs sampled frequencies",
                &format!("{p}.initial_samples_hz"),
            )?;
            let mut samples = vec![];
            let mut last = 0.;
            for (i, f) in rows(&r["initial_samples_hz"]).iter().enumerate() {
                let q = format!("{p}.initial_samples_hz[{i}]");
                let f = number(f, &q)?;
                require(
                    f > last,
                    "OUT_OF_DOMAIN",
                    "samples must be strictly increasing",
                    &q,
                )?;
                require(
                    bands.iter().any(|[a, b]| f >= *a && f <= *b),
                    "OUT_OF_DOMAIN",
                    "sample lies outside the declared band",
                    &q,
                )?;
                last = f;
                samples.push(f);
            }
            require(
                bands
                    .iter()
                    .all(|[a, b]| samples.contains(a) && samples.contains(b)),
                "BAND_EDGE_UNSAMPLED",
                "both band edges must be sampled",
                &format!("{p}.initial_samples_hz"),
            )?;
        }
        "array" => {
            closed(
                r,
                &p,
                &[
                    "rows",
                    "columns",
                    "spacing_m",
                    "coordinate_convention",
                    "polarization",
                ],
                &["spacing_origin", "spacing_note"],
            )?;
            require(
                r["rows"].as_u64() == Some(4) && r["columns"].as_u64() == Some(4),
                "ARCHITECTURE_MISMATCH",
                "the aperture is user-fixed at 4 x 4",
                &format!("{p}.rows"),
            )?;
            require(
                r["spacing_m"].is_array() && rows(&r["spacing_m"]).len() == 2,
                "INVALID_TYPE",
                "spacing_m is [dx, dy]",
                &format!("{p}.spacing_m"),
            )?;
            for (i, n) in rows(&r["spacing_m"]).iter().enumerate() {
                let q = format!("{p}.spacing_m[{i}]");
                require(
                    number(n, &q)? > 0.,
                    "OUT_OF_DOMAIN",
                    "spacing must be positive",
                    &q,
                )?;
            }
            require(
                r["coordinate_convention"] == "shared_v1",
                "UNKNOWN_CONVENTION",
                "coordinate convention must be shared_v1",
                &format!("{p}.coordinate_convention"),
            )?;
        }
        "control" => {
            closed(
                r,
                &p,
                &[
                    "bits_per_channel",
                    "nominal_phase_states_rad",
                    "logical_channel_order",
                    "register_word_bits",
                    "hardware_wire_protocol_ref",
                    "beam_symmetry_expectation",
                ],
                &[],
            )?;
            require(
                r["bits_per_channel"].as_u64() == Some(1),
                "ARCHITECTURE_MISMATCH",
                "each channel has one bit",
                &format!("{p}.bits_per_channel"),
            )?;
            require(
                rows(&r["nominal_phase_states_rad"]).len() == 2
                    && number(&r["nominal_phase_states_rad"][0], &p)? == 0.
                    && number(&r["nominal_phase_states_rad"][1], &p)? == PI,
                "ARCHITECTURE_MISMATCH",
                "nominal states are 0 and +pi; fixed offsets are a distinct physical variant",
                &format!("{p}.nominal_phase_states_rad"),
            )?;
            require(
                r["register_word_bits"].as_u64() == Some(16),
                "ARCHITECTURE_MISMATCH",
                "the logical word has sixteen bits",
                &format!("{p}.register_word_bits"),
            )?;
            require(
                r["logical_channel_order"] == "row_major_y_then_x",
                "UNKNOWN_CONVENTION",
                "logical order must be row_major_y_then_x",
                &format!("{p}.logical_channel_order"),
            )?;
            require(
                r["beam_symmetry_expectation"] == "conjugate_pair_uniform_baseline",
                "ARCHITECTURE_CONSTRAINT",
                "the uniform-baseline binary formulation has conjugate-paired lobes",
                &format!("{p}.beam_symmetry_expectation"),
            )?;
        }
        "ports" => {
            closed(
                r,
                &p,
                &[
                    "external_rf_input",
                    "antenna_port_ids",
                    "antenna_port_count",
                    "canonical_reference_ohm",
                ],
                &[],
            )?;
            require(
                rows(&r["antenna_port_ids"]).len() == 16 && r["antenna_port_count"] == 16,
                "PORT_BINDING_MISSING",
                "exactly sixteen antenna ports",
                &format!("{p}.antenna_port_ids"),
            )?;
            let mut seen = BTreeSet::new();
            for id in rows(&r["antenna_port_ids"])
                .iter()
                .chain(std::iter::once(&r["external_rf_input"]))
            {
                let id = identifier(id, &p)?;
                require(seen.insert(id), "DUPLICATE_ID", "port IDs are unique", &p)?;
            }
            require(
                r["antenna_port_ids"]
                    == json!(
                        crate::design::channel_ids()
                            .iter()
                            .map(|c| format!("port_ant_{c}"))
                            .collect::<Vec<_>>()
                    ),
                "PORT_BINDING_MISSING",
                "antenna ports are ordered by stable channel ID",
                &format!("{p}.antenna_port_ids"),
            )?;
            require(
                number(
                    &r["canonical_reference_ohm"],
                    &format!("{p}.canonical_reference_ohm"),
                )? > 0.,
                "PORT_REFERENCE_MISMATCH",
                "reference impedance must be real positive",
                &format!("{p}.canonical_reference_ohm"),
            )?;
        }
        "models" => {
            closed(
                r,
                &p,
                &[
                    "technology_manifest_ref",
                    "requested_evidence",
                    "fabrication_signoff_required_for_fabrication_claim",
                ],
                &["technology_status"],
            )?;
            require(
                [
                    "analytical",
                    "surrogate",
                    "device_circuit",
                    "em_extracted",
                    "integrated_cosim",
                    "measured",
                ]
                .contains(&s(&r["requested_evidence"])),
                "UNKNOWN_ENUM",
                "unknown evidence domain",
                &format!("{p}.requested_evidence"),
            )?;
            require(
                r["fabrication_signoff_required_for_fabrication_claim"] == true,
                "ARCHITECTURE_CONSTRAINT",
                "a fabrication claim always needs signoff",
                &format!("{p}.fabrication_signoff_required_for_fabrication_claim"),
            )?;
        }
        "development_profile" => {
            closed(
                r,
                &p,
                &[
                    "origin",
                    "input_power_sweep_dbm",
                    "target_feed_power_dbm",
                    "target_feed_power_plane",
                    "ambient_cases_k",
                    "pattern_coverage",
                    "digital_state_count",
                ],
                &[],
            )?;
            require(
                rows(&r["input_power_sweep_dbm"]).len() == 2,
                "INVALID_TYPE",
                "sweep requires two endpoints",
                &format!("{p}.input_power_sweep_dbm"),
            )?;
            require(
                number(&r["input_power_sweep_dbm"][0], &p)?
                    <= number(&r["input_power_sweep_dbm"][1], &p)?,
                "OUT_OF_DOMAIN",
                "sweep must be ordered",
                &format!("{p}.input_power_sweep_dbm"),
            )?;
            number(
                &r["target_feed_power_dbm"],
                &format!("{p}.target_feed_power_dbm"),
            )?;
            for (i, n) in rows(&r["ambient_cases_k"]).iter().enumerate() {
                let q = format!("{p}.ambient_cases_k[{i}]");
                require(
                    number(n, &q)? > 0.,
                    "OUT_OF_DOMAIN",
                    "absolute temperature must be positive",
                    &q,
                )?;
            }
            let b = &v["budget_allocations"];
            closed(
                b,
                "system_spec.budget_allocations",
                &[
                    "origin",
                    "input_power_dbm",
                    "distribution_excess_loss_db",
                    "phase_cell_loss_db",
                    "amplifier_gain_db",
                    "transition_loss_db",
                ],
                &["note"],
            )?;
            power_budget(b)?;
        }
        _ => unreachable!(),
    }
    Ok(())
}
pub fn validate_spec(v: &Value) -> Vec<Value> {
    if let Err(e) = closed(
        v,
        "system_spec",
        &[
            "schema",
            "schema_version",
            "system_id",
            "architecture",
            "architecture_comparison",
            "requirements_origin",
            "mode",
            "frequency",
            "array",
            "control",
            "ports",
            "models",
            "limits",
            "development_profile",
            "beam_requests",
            "budget_allocations",
            "optimization_order",
            "requirements",
            "extension_boundaries",
        ],
        &[],
    ) {
        return vec![e.issue()];
    }
    let mut issues = vec![];
    if v["schema"] != "metahz.rfdesign-system-spec/v1" || v["schema_version"] != "1.0" {
        issues.push(
            Error::new(
                "UNSUPPORTED_SCHEMA",
                "unsupported system-spec schema or version",
                "system_spec.schema",
            )
            .issue(),
        );
    }
    for section in [
        "architecture",
        "frequency",
        "array",
        "control",
        "ports",
        "models",
        "development_profile",
    ] {
        if let Err(e) = check_section(v, section) {
            let mut i = e.issue();
            i["affected_commands"] = json!(["01"]);
            i["repair_action"] = json!("correct the field named in field_path");
            issues.push(i);
        }
    }
    let mut beams = BTreeSet::new();
    if !v["beam_requests"].is_array() {
        issues.push(
            Error::new(
                "INVALID_TYPE",
                "beam_requests is a list",
                "system_spec.beam_requests",
            )
            .issue(),
        );
    }
    for (i, r) in rows(&v["beam_requests"]).iter().enumerate() {
        let p = format!("system_spec.beam_requests[{i}]");
        let check = (|| -> Result<()> {
            closed(
                r,
                &p,
                &[
                    "id",
                    "theta_rad",
                    "phi_rad",
                    "frequency_hz",
                    "lobe_expectation",
                ],
                &["origin", "note"],
            )?;
            let id = identifier(&r["id"], &format!("{p}.id"))?;
            require(
                beams.insert(id),
                "DUPLICATE_ID",
                "beam request IDs are unique",
                &format!("{p}.id"),
            )?;
            let theta = number(&r["theta_rad"], &format!("{p}.theta_rad"))?;
            number(&r["phi_rad"], &format!("{p}.phi_rad"))?;
            require(
                (0. ..=PI).contains(&theta),
                "OUT_OF_DOMAIN",
                "theta is the polar angle in [0, pi]",
                &format!("{p}.theta_rad"),
            )?;
            require(
                number(&r["frequency_hz"], &format!("{p}.frequency_hz"))? > 0.,
                "OUT_OF_DOMAIN",
                "frequency must be positive",
                &format!("{p}.frequency_hz"),
            )?;
            require(
                ["conjugate_pair", "unique"].contains(&s(&r["lobe_expectation"])),
                "UNKNOWN_ENUM",
                "lobe_expectation is conjugate_pair or unique",
                &format!("{p}.lobe_expectation"),
            )?;
            require(
                !(r["lobe_expectation"] == "unique" && 1e-9 < theta && theta < PI - 1e-9),
                "UNIQUE_BEAM_UNREACHABLE_UNIFORM_BINARY",
                "uniform binary weights retain an equal-magnitude mirrored lobe",
                &format!("{p}.lobe_expectation"),
            )?;
            Ok(())
        })();
        if let Err(e) = check {
            let mut i = e.issue();
            i["affected_commands"] = json!(["01", "11"]);
            issues.push(i);
        }
    }
    if !v["requirements"].is_array() {
        issues.push(
            Error::new(
                "INVALID_TYPE",
                "requirements is a list",
                "system_spec.requirements",
            )
            .issue(),
        );
    }
    let mut seen = BTreeSet::new();
    for (i, r) in rows(&v["requirements"]).iter().enumerate() {
        let p = format!("system_spec.requirements[{i}]");
        let check = (|| -> Result<()> {
            validate_requirement(r, &p)?;
            require(
                seen.insert(s(&r["id"])),
                "DUPLICATE_ID",
                "requirement IDs are unique",
                &format!("{p}.id"),
            )?;
            for b in rows(&r["scope"]["beam_request_ids"]) {
                require(
                    beams.contains(s(b)),
                    "UNKNOWN_REFERENCE",
                    "beam request is not declared",
                    &format!("{p}.scope.beam_request_ids"),
                )?;
            }
            Ok(())
        })();
        if let Err(e) = check {
            let mut i = e.issue();
            i["affected_commands"] = json!(["01", "03"]);
            issues.push(i);
        }
    }
    for fixed in ["req_active_die_count", "req_independent_binary_channels"] {
        if !rows(&v["requirements"])
            .iter()
            .any(|r| r["id"] == fixed && r["role"] == "hard_constraint" && r["origin"] == "user")
        {
            issues.push(
                Error::new(
                    "USER_REQUIREMENT_WEAKENED",
                    format!(
                        "{fixed} is a user-fixed hard constraint and cannot be removed or demoted"
                    ),
                    "system_spec.requirements",
                )
                .related(vec![fixed.into()])
                .issue(),
            );
        }
    }
    sorted_issues(issues)
}
fn power_budget(b: &Value) -> Result<Value> {
    let mut values = std::collections::BTreeMap::new();
    for k in [
        "input_power_dbm",
        "distribution_excess_loss_db",
        "phase_cell_loss_db",
        "amplifier_gain_db",
        "transition_loss_db",
    ] {
        values.insert(k, number(&b[k], k)?);
    }
    for k in [
        "distribution_excess_loss_db",
        "phase_cell_loss_db",
        "transition_loss_db",
    ] {
        require(
            values[k] >= 0.,
            "OUT_OF_DOMAIN",
            "a passive loss allocation cannot be negative",
            k,
        )?;
    }
    let split = 10. * 16_f64.log10();
    let branch = values["input_power_dbm"] - split - values["distribution_excess_loss_db"];
    let amp_in = branch - values["phase_cell_loss_db"];
    let amp_out = amp_in + values["amplifier_gain_db"];
    let feed = amp_out - values["transition_loss_db"];
    require(
        [branch, amp_in, amp_out, feed]
            .iter()
            .all(|f| f.is_finite()),
        "NON_FINITE_NUMBER",
        "allocation must be finite",
        "budget",
    )?;
    Ok(
        json!({"schema":"metahz.rfdesign-power-budget/v1","evidence_domain":"analytical","validity_note":"matched small-signal scalar allocation; coupling, mismatch and compression require the assembled network solution","ways":16,"allocations_db":{"ideal_split":split,"distribution_excess_loss":values["distribution_excess_loss_db"],"phase_cell_loss":values["phase_cell_loss_db"],"amplifier_gain":values["amplifier_gain_db"],"transition_loss":values["transition_loss_db"]},"plane_power_dbm":{"external_rf_input":values["input_power_dbm"],"distribution_branch_output":branch,"phase_cell_output":amp_in,"amplifier_output":amp_out,"antenna_feed":feed},"plane_order":["external_rf_input","distribution_branch_output","phase_cell_output","amplifier_output","antenna_feed"]}),
    )
}
pub fn derived_budget(v: &Value) -> Result<Value> {
    let b = &v["budget_allocations"];
    let budget = power_budget(b)?;
    let target = number(
        &v["development_profile"]["target_feed_power_dbm"],
        "target_feed_power_dbm",
    )?;
    let mut zero = b.clone();
    zero["amplifier_gain_db"] = json!(0.);
    let required = target
        - number(
            &power_budget(&zero)?["plane_power_dbm"]["antenna_feed"],
            "antenna_feed",
        )?;
    let spacing = &v["array"]["spacing_m"];
    let high = rows(&v["frequency"]["intervals_hz"])
        .iter()
        .map(|x| number(&x[1], "band"))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .fold(f64::NEG_INFINITY, f64::max);
    let theta = rows(&v["beam_requests"])
        .iter()
        .map(|x| number(&x["theta_rad"], "theta"))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .fold(f64::NEG_INFINITY, f64::max);
    let limit = 299792458. / high / (1. + theta.sin());
    let dx = number(&spacing[0], "dx")?;
    let dy = number(&spacing[1], "dy")?;
    Ok(
        json!({"schema":"metahz.rfdesign-derived-budget/v1","evidence_domain":"analytical","origin":"derived_budget","power_budget":budget,"required_amplifier_gain_db_for_target_feed":required,"target_feed_power_dbm":target,"center_wavelength_m":299792458./number(&v["frequency"]["center_hz"],"center_hz")?,"center_span_m":[3.*dx,3.*dy],"grating_lobe_screen":{"kind":"one_dimensional_continuous_phase_screen","max_frequency_hz":high,"max_requested_theta_rad":theta,"spacing_limit_m":limit,"satisfied":dx.max(dy)<=limit,"does_not_cover":["binary quantization lobes","finite-array sidelobes","mutual coupling","substrate modes"]}}),
    )
}
