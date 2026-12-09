//! Exact retained original profile admission, including every family member.
use super::*;
use std::sync::OnceLock;
pub(super) const PROBES: [[f64; 3]; 6] = [
    [0.013, 0.007, 0.012],
    [-0.023, 0.009, 0.018],
    [0.031, -0.008, -0.016],
    [0.001, 0.003, 0.009],
    [-0.011, -0.013, 0.029],
    [0.019, -0.018, -0.022],
];
pub(super) fn policy() -> &'static Value {
    static P: OnceLock<Value> = OnceLock::new();
    P.get_or_init(|| {
        serde_json::from_str(include_str!("policy.json")).expect("embedded original policy JSON")
    })
}
pub(super) fn require(ok: bool, why: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(why.into()) }
}
pub(super) fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|n| n.is_finite())
        .ok_or("Finite profile number missing".into())
}
pub(super) fn errors(v: &Value, limits: &Value) -> Result<()> {
    for (k, limit) in limits.as_object().ok_or("Limits missing")? {
        require(
            (0.0..=number(limit)?).contains(&number(&v[k])?),
            "Retained comparison exceeds original limit",
        )?;
    }
    Ok(())
}
pub(super) fn currents(v: &Value, count: usize) -> Result<Vec<surface::C>> {
    contract::arrays::floats(v, Some(&[count, 2]), true)
        .map(|a| a.chunks_exact(2).map(|v| surface::C(v[0], v[1])).collect())
}
pub(super) fn validate(v: &Value) -> Result<()> {
    let p = policy();
    require(
        v["schema"] == "metaclaw.flexible-surface-qualification-profile/1"
            && v["passed"] == true
            && v["profile_id"] == p["profile_id"]
            && v["scope"] == p["scope"]
            && v["current_projection_policy_id"] == p["current_projection_policy_id"]
            && v["limits"] == p["limits"]
            && v["default_numerical_policy"] == p["numerical"]
            && v["evidence"]
                .as_str()
                .is_some_and(|s| !s.is_empty() && s.len() <= 2048)
            && v["probe_points_m"] == json!(PROBES),
        "Original profile identity, policy or probes differ",
    )?;
    let states = v["states"]
        .as_array()
        .filter(|s| s.len() == 31)
        .ok_or("Exactly31 profile states required")?;
    let mut counts = [0; 3];
    for (i, s) in states.iter().enumerate() {
        require(
            s["index"].as_u64() == Some(i as u64)
                && s["passed"] == true
                && number(&s["curvature_m_inv"])? == contract::curvature(i)?
                && s["errors"]["shared_probe_count"] == 6,
            "Ordered passed curvature/probe record missing",
        )?;
        errors(&s["errors"], &p["limits"])?;
        for key in ["default_e_v_per_m", "default_h_a_per_m"] {
            let a = s[key]
                .as_array()
                .filter(|a| a.len() == 6)
                .ok_or("Six reference fields required")?;
            for row in a {
                let row = row
                    .as_array()
                    .filter(|a| a.len() == 3)
                    .ok_or("Three components required")?;
                for pair in row {
                    let pair = pair
                        .as_array()
                        .filter(|a| a.len() == 2)
                        .ok_or("Complex pair required")?;
                    number(&pair[0])?;
                    number(&pair[1])?;
                }
            }
        }
        let a = number(&s["default_accepted_power_w"])?;
        let r = number(&s["default_radiated_power_w"])?;
        let reflection = s["default_s11"]
            .as_array()
            .filter(|a| a.len() == 2)
            .ok_or("Reflection pair missing")?;
        let reflection = surface::C(number(&reflection[0])?, number(&reflection[1])?);
        let balance = (a - r).abs() / a;
        require(
            a > 0.
                && r > 0.
                && balance <= 0.01
                && (balance - number(&s["errors"]["default_power_balance_relative"])?).abs()
                    <= 1e-10
                && (a - (1. - reflection.abs().powi(2))).abs() <= 1e-8,
            "Retained normalization or power balance differs",
        )?;
        for (j, k) in [
            "default_coefficients_c_a",
            "default_coefficients_d_a",
            "default_coefficients_m_v",
        ]
        .iter()
        .enumerate()
        {
            let n = s[*k]["shape"][0]
                .as_u64()
                .filter(|n| *n > 0 && *n <= 200000)
                .ok_or("Current count invalid")? as usize;
            currents(&s[*k], n)?;
            require(
                i == 0 || counts[j] == n,
                "Family current discretization changes",
            )?;
            counts[j] = n;
        }
    }
    let required = p["numerical"].as_object().ok_or("Policy absent")?;
    let reference = v["reference_numerical_policy"]
        .as_object()
        .ok_or("Reference policy absent")?;
    let omitted = [
        "true_residual_method",
        "operator_spool_budget_bytes",
        "preconditioner_policy",
    ];
    let mutable = [
        "max_step_m",
        "mesh_policy",
        "local_refinement",
        "solve_method",
        "assembly_workers",
    ];
    require(
        reference.len() + omitted.len() == required.len(),
        "Reference policy incomplete",
    )?;
    for (k, value) in required {
        if !omitted.contains(&k.as_str()) {
            let actual = reference.get(k).ok_or("Reference field missing")?;
            require(
                mutable.contains(&k.as_str()) || actual == value,
                "Reference changed fixed physics/policy",
            )?;
        }
    }
    require(
        v["reference_numerical_policy"]["solve_method"] == "dense"
            && number(&v["reference_numerical_policy"]["max_step_m"])?
                <= number(&p["numerical"]["max_step_m"])?
            && number(&v["reference_numerical_policy"]["local_refinement"])?
                >= number(&p["numerical"]["local_refinement"])?,
        "Reference does not refine default",
    )?;
    for key in [
        "three_resolution_pilots",
        "bounded_dense_production_mesh_comparisons",
    ] {
        let rows = v[key]
            .as_array()
            .filter(|a| a.len() == 3)
            .ok_or("Three extreme/flat comparisons required")?;
        for (i, r) in [0, 15, 30].iter().zip(rows) {
            require(r["index"].as_u64() == Some(*i), "Pilot state order differs")?;
            if key == "three_resolution_pilots" {
                let counts = r["mesh_triangle_counts"]
                    .as_array()
                    .filter(|a| a.len() == 3)
                    .ok_or("Three meshes absent")?;
                let counts = counts
                    .iter()
                    .map(|v| {
                        v.as_u64()
                            .filter(|n| *n > 0)
                            .ok_or("Invalid mesh count".into())
                    })
                    .collect::<Result<Vec<_>>>()?;
                let policies = r["numerical_policies"]
                    .as_array()
                    .filter(|a| a.len() == 3)
                    .ok_or("Three policies absent")?;
                require(
                    counts[0] < counts[1]
                        && counts[1] < counts[2]
                        && r["candidate_step_pass"] == true
                        && policies[0] != policies[1]
                        && policies[1] != policies[2]
                        && policies[2] == v["reference_numerical_policy"]
                        && policies
                            .iter()
                            .all(|q| q.as_object().is_some_and(|q| q.keys().eq(reference.keys()))),
                    "Distinct passing refinement missing",
                )?;
                errors(&r["middle_to_reference"], &p["limits"])?;
                require(
                    r["middle_to_reference"]["shared_probe_count"] == 6,
                    "Refinement probes differ",
                )?;
            } else {
                require(
                    r["passed"] == true
                        && r["relative_gate"] == 1e-5
                        && r["s_absolute_gate"] == 1e-6,
                    "Bounded comparison policy differs",
                )?;
                errors(
                    &r["errors"],
                    &json!({"complex_s11_absolute_error":1e-6,"electric_relative_error":1e-5,
                    "magnetic_relative_error":1e-5,"c_relative_error":1e-5,"d_relative_error":1e-5,"m_relative_error":1e-5}),
                )?;
            }
        }
    }
    let suite = &v["independent_reference_suite"];
    require(
        suite["schema"] == "metaclaw.flexible-surface-reference-suite/1"
            && suite["kind"] == "operator_and_boundary_fixtures"
            && p["reference_counts"]
                .as_object()
                .unwrap()
                .iter()
                .all(|(k, v)| suite[k] == *v),
        "Independent fixture roster differs",
    )?;
    errors(suite, &p["reference_limits"])
}
pub(super) fn get() -> Result<&'static Value> {
    static P: OnceLock<Result<Value>> = OnceLock::new();
    P.get_or_init(|| {
        let v: Value =
            serde_json::from_str(include_str!("profile.json")).map_err(|e| e.to_string())?;
        validate(&v)?;
        Ok(v)
    })
    .as_ref()
    .map_err(Clone::clone)
}
