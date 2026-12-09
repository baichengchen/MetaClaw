//! Explicit prospective source admission; no circuit or source equations.
use super::*;

pub const FINE_PEAKS: [f64; 3] = [0.20, 0.22, 0.24];
pub const LOWER_PEAKS: [f64; 3] = [0.04, 0.08, 0.12];
pub const LOWER_GRID_ID: &str = "bfq790-literal-iso-04-08-12-2mhz-v1";
pub const GRID_ID: &str = "bfq790-literal-iso-20-22-24-2mhz-v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PeriodicGridPolicy {
    #[serde(rename = "literal_iso_20_22_24_grid1024_2048_4096_v1")]
    LiteralIso20To24Base1024V1,
    #[serde(rename = "literal_iso_04_08_12_grid1024_2048_4096_v1")]
    LiteralIso04To12Base1024V1,
}
pub fn periodic_grids(spec: &Spec) -> [usize; 3] {
    if spec.periodic_grid_policy.is_some() {
        [1024, 2048, 4096]
    } else {
        [512, 1024, 2048]
    }
}
pub fn periodic_input_schema(spec: &Spec) -> &'static str {
    if is_lower_periodic_point(spec) {
        "metaclaw.bfq790-periodic-from-accepted-hb/3"
    } else if spec.periodic_grid_policy.is_some() {
        "metaclaw.bfq790-periodic-from-accepted-hb/2"
    } else {
        "metaclaw.bfq790-periodic-from-accepted-hb/1"
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DriveGridPolicy {
    #[serde(rename = "literal_iso_20_22_24_v1")]
    LiteralIso20To24V1,
    #[serde(rename = "literal_iso_20_22_24_pss_v1")]
    LiteralIso20To24PssV1,
    #[serde(rename = "literal_iso_04_08_12_pss_v1")]
    LiteralIso04To12PssV1,
}

pub fn is_periodic_point(spec: &Spec) -> bool {
    matches!(
        spec.drive_grid_policy,
        Some(DriveGridPolicy::LiteralIso20To24PssV1 | DriveGridPolicy::LiteralIso04To12PssV1)
    )
}

pub fn is_lower_periodic_point(spec: &Spec) -> bool {
    spec.drive_grid_policy == Some(DriveGridPolicy::LiteralIso04To12PssV1)
}
pub fn lower_refinement(peak: f64) -> Option<RefinementPolicy> {
    [
        (0.04, RefinementPolicy::Legacy79To159),
        (0.08, RefinementPolicy::Higher255To511),
        (0.12, RefinementPolicy::Higher511To1023),
    ]
    .into_iter()
    .find_map(|(v, policy)| (peak == v).then_some(policy))
}
fn fixed_recipe_mismatch(r: &Bfq790AmplifierRecipe) -> bool {
    let s = &r.scales;
    let region = &r.numerical_region;
    r.compatibility_profile != Bfq790CompatibilityProfile::LiteralCommittee12
        || r.thermal_profile != ThermalProfile::Isothermal
        || r.ambient_temperature_k != 298.15
        || r.vcc_v != 2.
        || r.vbb_v != 0.78
        || !matches!(r.emitter, EmitterConnection::Grounded)
        || r.base_bias_choke.henries != 47e-6
        || r.collector_bias_choke.henries != 47e-6
        || r.base_bias_choke.winding_ohms != 0.5
        || r.collector_bias_choke.winding_ohms != 0.5
        || r.input_coupling_farads != 10e-9
        || r.output_coupling_farads != 10e-9
        || r.source_ohms != 50.
        || r.load_ohms != 50.
        || s.voltage_state_v != 1.
        || s.branch_current_a != 0.05
        || s.excess_phase_current_equivalent_a != 0.05
        || s.temperature_rise_k != 25.
        || s.electrical_equation_a != 0.05
        || s.voltage_equation_v != 1.
        || !matches!(
            s.thermal_equation,
            ThermalEquationScale::IsothermalConstraint { kelvin: 1. }
        )
        || region.external_vbe_v != [-1.9, 1.2]
        || region.external_vce_v != [-0.2, 5.]
        || region.junction_temperature_k != [273.15, 423.15]
        || region.signed_total_collector_current_a != [-0.3, 0.6]
        || region.maximum_frequency_hz != 6e9
}
fn validate_lower(spec: &Spec) -> Result<()> {
    let [peak] = spec.drive_peaks_v.as_slice() else {
        return Err(invalid("one exact lower-domain retained point"));
    };
    let policy =
        lower_refinement(*peak).ok_or_else(|| invalid("fixed lower-domain04/08/12 roster"))?;
    let expected_budget = if *peak == 0.12 { Some((60, 960)) } else { None };
    if !is_lower_periodic_point(spec)
        || spec.periodic_grid_policy != Some(PeriodicGridPolicy::LiteralIso04To12Base1024V1)
        || spec.schema != "metaclaw.bfq790-rf-spec/3"
        || spec.stage != Stage::PublicSmoke
        || spec.refinement_policy != policy
        || spec
            .krylov_budget
            .map(|v| (v.restart, v.maximum_iterations))
            != expected_budget
        || fixed_recipe_mismatch(&spec.recipe)
        || spec.initial_fourier_guess.is_some()
        || spec.finite_spectral_reference.as_ref().is_none_or(|c| {
            c.reported_modes != (1..=19).map(|h| vec![h]).collect::<Vec<_>>()
                || c.maximum_audit_samples != 65536
                || c.maximum_audit_workspace_bytes != 512 * 1024 * 1024
        })
    {
        return Err(invalid(
            "fixed literalISO04/08/12 accepted-HB PSS source contract",
        ));
    }
    Ok(())
}

pub fn validate(spec: &Spec) -> Result<()> {
    if is_lower_periodic_point(spec)
        || spec.periodic_grid_policy == Some(PeriodicGridPolicy::LiteralIso04To12Base1024V1)
    {
        return validate_lower(spec);
    }
    if spec.periodic_grid_policy.is_some()
        && (!is_periodic_point(spec)
            || spec.drive_peaks_v.len() != 1
            || !FINE_PEAKS.contains(&spec.drive_peaks_v[0]))
    {
        return Err(invalid(
            "explicit finer PSS grid only for original literalISO20/22/24 accepted-HB points",
        ));
    }
    let Some(policy) = spec.drive_grid_policy else {
        // Preserve the original guard and its failure for every old request.
        if spec.schema != "metaclaw.bfq790-rf-spec/1"
            || spec.drive_peaks_v.is_empty()
            || spec.drive_peaks_v.iter().any(|v| !PEAKS.contains(v))
            || spec.drive_peaks_v.windows(2).any(|v| v[1] <= v[0])
        {
            return Err(invalid("frozen finite19drive roster/subset"));
        }
        return Ok(());
    };
    if spec.schema != "metaclaw.bfq790-rf-spec/2"
        || spec.stage
            != if is_periodic_point(spec) {
                Stage::PublicSmoke
            } else {
                Stage::HbScreen
            }
        || spec.drive_peaks_v.len() != 1
        || !FINE_PEAKS.contains(&spec.drive_peaks_v[0])
        || spec.refinement_policy != RefinementPolicy::Higher511To1023
        || spec
            .krylov_budget
            .is_none_or(|v| v.restart != 60 || v.maximum_iterations != 960)
        || fixed_recipe_mismatch(&spec.recipe)
    {
        return Err(invalid(
            "explicit literalISO20/22/24 fixed-grid source contract",
        ));
    }
    if policy == DriveGridPolicy::LiteralIso20To24PssV1
        && (spec.initial_fourier_guess.is_some()
            || spec.finite_spectral_reference.as_ref().is_none_or(|c| {
                c.reported_modes != (1..=19).map(|h| vec![h]).collect::<Vec<_>>()
                    || c.maximum_audit_samples != 65536
                    || c.maximum_audit_workspace_bytes != 512 * 1024 * 1024
            }))
    {
        return Err(invalid(
            "explicit accepted-HB periodic point and finite spectral controls",
        ));
    }
    Ok(())
}

pub fn contract(spec: &Spec) -> Result<Option<Value>> {
    validate(spec)?;
    if is_lower_periodic_point(spec) {
        return Ok(Some(
            json!({"schema":"metaclaw.bfq790-finite-pss-point/3","grid_id":LOWER_GRID_ID,
            "source_spec_schema":"metaclaw.bfq790-rf-spec/3","fixed_retained_points_v":LOWER_PEAKS,
            "point_source_peak_v":spec.drive_peaks_v[0],"profile":"literal_committee12","thermal_profile":"isothermal","carrier_hz":2e6,
            "periodic_grid_policy":spec.periodic_grid_policy,"actual_required_grids":periodic_grids(spec),
            "accepted_HB_retention_is_original_per_point":true,"requires_separately_bound_accepted_HB_spectrum":true,
            "PSS_qualification_pending":true,"plateau_or_continuous_domain_claim":false,"native_silicon_qualified":false}),
        ));
    }
    if is_periodic_point(spec) {
        let mut value = json!({
            "schema":if spec.periodic_grid_policy.is_some(){"metaclaw.bfq790-finite-pss-point/2"}else{"metaclaw.bfq790-finite-pss-point/1"},
            "grid_id":GRID_ID,"source_spec_schema":"metaclaw.bfq790-rf-spec/2",
            "complete_parent_HB_grid_source_peak_v":FINE_PEAKS,
            "point_source_peak_v":spec.drive_peaks_v[0],
            "profile":"literal_committee12","thermal_profile":"isothermal","carrier_hz":2e6,
            "requires_separately_bound_accepted_HB_spectrum":true,
            "PSS_qualification_pending":true,"native_silicon_qualified":false
        });
        if let Some(policy) = spec.periodic_grid_policy {
            value["periodic_grid_policy"] = json!(policy);
            value["actual_required_grids"] = json!(periodic_grids(spec));
        }
        return Ok(Some(value));
    }
    Ok(spec.drive_grid_policy.map(|_| json!({
        "schema":"metaclaw.bfq790-finite-drive-grid/1",
        "grid_id":GRID_ID,
        "source_spec_schema":"metaclaw.bfq790-rf-spec/2",
        "complete_grid_source_peak_v":FINE_PEAKS,
        "point_source_peak_v":spec.drive_peaks_v[0],
        "profile":"literal_committee12","thermal_profile":"isothermal","carrier_hz":2e6,
        "complete_grid_required_for_plateau":true,
        "plateau_scope":"only200/220/240mV three new accepted nodes and their two adjacent intervals;180mV initial seed is not a mixed-grid shortcut",
        "maximum_slope_both_available_and_netdelivered":0.1,
        "minimum_gain_loss_db":1.,
        "original19drive_family_promoted":false,"PSS_native_silicon_qualified":false
    })))
}

pub fn annotate_readback(spec: &Spec, mut value: Value) -> Result<Value> {
    if let Some(contract) = contract(spec)? {
        value["schema"] = json!("metaclaw.bfq790-hb-screen-readback/3");
        value["source_contract"] = contract;
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fine(peak: f64) -> Spec {
        let mut s = crate::tests::spec(
            Bfq790CompatibilityProfile::LiteralCommittee12,
            ThermalProfile::Isothermal,
        );
        s.schema = "metaclaw.bfq790-rf-spec/2".into();
        s.recipe.vbb_v = 0.78;
        let voltage = s.recipe.build().unwrap().voltage_form().unwrap();
        s.qualified_dc_voltage_state = voltage.initial_state.clone();
        s.qualified_dc_voltage_binding = serde_json::to_value(voltage).unwrap();
        s.stage = Stage::HbScreen;
        s.drive_grid_policy = Some(DriveGridPolicy::LiteralIso20To24V1);
        s.drive_peaks_v = vec![peak];
        s.refinement_policy = RefinementPolicy::Higher511To1023;
        s.krylov_budget = Some(KrylovBudget {
            restart: 60,
            maximum_iterations: 960,
        });
        s
    }
    #[test]
    fn all_three_named_points_lower_through_unchanged_rust_factory_and_declare_complete_grid() {
        for (peak, current) in [(0.20, 0.002), (0.22, 0.0022), (0.24, 0.0024)] {
            let s = fine(peak);
            let (q, b, base) = prepare(&s).unwrap();
            assert_eq!(q.network.dimension(), 33);
            assert_eq!(base.network.dimension(), 33);
            assert_eq!(b["actual_voltage_dimension"], 35);
            assert_eq!(b["qf_evaluated_during_preparation"], false);
            let job::Analysis::HbRefined {
                source,
                lattice,
                options,
                ..
            } = q.analysis
            else {
                panic!()
            };
            assert_eq!(lattice.orders, [511]);
            assert_eq!(options.newton.absolute_tolerance, 1e-11);
            let rf = source.last().unwrap();
            assert_eq!(rf.mode, [1]);
            assert!((rf.re - current).abs() < 1e-18);
            assert_eq!(rf.im, 0.);
            let c = &b["source_contract"];
            assert_eq!(c["grid_id"], GRID_ID);
            assert_eq!(c["complete_grid_source_peak_v"], json!([0.20, 0.22, 0.24]));
            assert_eq!(c["point_source_peak_v"], peak);
            assert_eq!(c["original19drive_family_promoted"], false);
        }
    }
    #[test]
    fn default_none_serde_and_original_guard_and_readback_shape_are_unchanged() {
        let mut s = crate::tests::spec(
            Bfq790CompatibilityProfile::LiteralCommittee12,
            ThermalProfile::Isothermal,
        );
        let value = serde_json::to_value(&s).unwrap();
        assert!(value.get("drive_grid_policy").is_none());
        let decoded: Spec = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(serde_json::to_value(decoded).unwrap(), value);
        let old = json!({"schema":"metaclaw.bfq790-hb-screen-readback/2","status":"HB_SCREEN_GATES_PASS"});
        assert_eq!(annotate_readback(&s, old.clone()).unwrap(), old);
        s.stage = Stage::HbScreen;
        s.drive_peaks_v = vec![0.20];
        assert!(prepare(&s).is_err());
        s.schema = "metaclaw.bfq790-rf-spec/2".into();
        assert!(prepare(&s).is_err());
    }
    #[test]
    fn versioned_readback_has_exact_fixed_source_contract_without_changing_proof() {
        let s = fine(0.22);
        let proof = json!({"unchanged_math":123});
        let v = annotate_readback(
            &s,
            json!({"schema":"metaclaw.bfq790-hb-screen-readback/2","proof":proof}),
        )
        .unwrap();
        assert_eq!(v["schema"], "metaclaw.bfq790-hb-screen-readback/3");
        assert_eq!(v["proof"], proof);
        assert_eq!(
            v["source_contract"]["source_spec_schema"],
            "metaclaw.bfq790-rf-spec/2"
        );
        assert_eq!(
            v["source_contract"]["complete_grid_required_for_plateau"],
            true
        );
    }
    #[test]
    fn fine_actual_request_binding_refuses_a_different_source_and_unknown_spec_field() {
        let s = fine(0.20);
        let (q, _, _) = prepare(&s).unwrap();
        let mut input = serde_json::to_value(q).unwrap();
        assert!(verify_hb_input(&s, &input).is_ok());
        input["analysis"]["source"][2]["re"] = json!(0.009);
        assert!(verify_hb_input(&s, &input).is_err());
        let mut value = serde_json::to_value(s).unwrap();
        value["qualified"] = json!(true);
        assert!(serde_json::from_value::<Spec>(value).is_err());
    }
    #[test]
    fn unknown_policy_wrong_version_arbitrary_drive_multinode_and_publicstage_refuse() {
        let base = fine(0.20);
        let mut value = serde_json::to_value(&base).unwrap();
        value["drive_grid_policy"] = json!("arbitrary_grid");
        assert!(serde_json::from_value::<Spec>(value).is_err());
        for peak in [0.18, 0.21, 0.23, 0.25, f64::NAN, f64::INFINITY] {
            let mut s = base.clone();
            s.drive_peaks_v = vec![peak];
            assert!(prepare(&s).is_err());
        }
        let mut s = base.clone();
        s.schema = "metaclaw.bfq790-rf-spec/1".into();
        assert!(prepare(&s).is_err());
        let mut s = base.clone();
        s.drive_peaks_v = vec![0.20, 0.22, 0.24];
        assert!(prepare(&s).is_err());
        let mut s = base;
        s.stage = Stage::PublicFamily;
        assert!(prepare(&s).is_err());
    }
    #[test]
    fn other_profile_thermal_recipe_scales_region_and_solver_controls_refuse_before_model() {
        let s = fine(0.20);
        let mut v = serde_json::to_value(s).unwrap();
        let changes = [
            ("compatibility_profile", json!("ngspice44_effective_v1")),
            ("thermal_profile", json!("self_heating_card2015")),
            ("vbb_v", json!(0.77)),
            ("vcc_v", json!(2.1)),
            ("source_ohms", json!(75.)),
            ("ambient_temperature_k", json!(300.)),
        ];
        for (field, value) in changes {
            let mut x = v.clone();
            x["recipe"][field] = value;
            assert!(prepare(&serde_json::from_value::<Spec>(x).unwrap()).is_err());
        }
        v["recipe"]["scales"]["branch_current_a"] = json!(0.1);
        assert!(prepare(&serde_json::from_value::<Spec>(v).unwrap()).is_err());
        let mut x = fine(0.20);
        x.recipe.numerical_region.external_vce_v = [-1., 8.];
        assert!(prepare(&x).is_err());
        let mut x = fine(0.20);
        x.refinement_policy = RefinementPolicy::Higher255To511;
        assert!(prepare(&x).is_err());
        let mut x = fine(0.20);
        x.krylov_budget = None;
        assert!(prepare(&x).is_err());
    }
    fn lower(peak: f64) -> Spec {
        let mut s = fine(0.20);
        s.schema = "metaclaw.bfq790-rf-spec/3".into();
        s.stage = Stage::PublicSmoke;
        s.drive_peaks_v = vec![peak];
        s.drive_grid_policy = Some(DriveGridPolicy::LiteralIso04To12PssV1);
        s.periodic_grid_policy = Some(PeriodicGridPolicy::LiteralIso04To12Base1024V1);
        s.refinement_policy = lower_refinement(peak).unwrap();
        s.krylov_budget = (peak == 0.12).then_some(KrylovBudget {
            restart: 60,
            maximum_iterations: 960,
        });
        s.finite_spectral_reference = Some(
            metaclaw_circuit::periodic_spectral::FiniteSpectralControls {
                reported_modes: (1..=19).map(|h| vec![h]).collect(),
                maximum_audit_samples: 65536,
                maximum_audit_workspace_bytes: 512 * 1024 * 1024,
            },
        );
        s
    }
    #[test]
    fn lower_points_keep_actual_original_retention_and_explicit_three_grid_source_contract() {
        for (peak, orders) in [(0.04, [79, 159]), (0.08, [255, 511]), (0.12, [511, 1023])] {
            let s = lower(peak);
            let (q, mapping, base) = prepare(&s).unwrap();
            assert_eq!(q.network.dimension(), 33);
            assert_eq!(base.network.dimension(), 33);
            assert_eq!(mapping["actual_voltage_dimension"], 35);
            assert_eq!(mapping["qf_evaluated_during_preparation"], false);
            assert_eq!(s.refinement_policy.orders(), orders);
            assert_eq!(periodic_grids(&s), [1024, 2048, 4096]);
            assert_eq!(
                periodic_input_schema(&s),
                "metaclaw.bfq790-periodic-from-accepted-hb/3"
            );
            let c = contract(&s).unwrap().unwrap();
            assert_eq!(c["fixed_retained_points_v"], json!([0.04, 0.08, 0.12]));
            assert_eq!(c["plateau_or_continuous_domain_claim"], false);
            assert!(matches!(
                q.analysis,
                job::Analysis::PowerCharacterization { .. }
            ));
        }
    }
    #[test]
    fn lower_point_policy_refuses_changed_retention_recipe_missing_proof_controls_and_cross_version()
     {
        let good = lower(0.08);
        for peak in [0.001, 0.06, 0.10, 0.18, 0.20, f64::NAN, f64::INFINITY] {
            let mut x = good.clone();
            x.drive_peaks_v = vec![peak];
            assert!(prepare(&x).is_err());
        }
        let mut x = good.clone();
        x.refinement_policy = RefinementPolicy::Higher511To1023;
        assert!(prepare(&x).is_err());
        let mut x = good.clone();
        x.recipe.vbb_v = 0.77;
        assert!(prepare(&x).is_err());
        let mut x = good.clone();
        x.recipe.thermal_profile = ThermalProfile::SelfHeatingCard2015;
        assert!(prepare(&x).is_err());
        let mut x = good.clone();
        x.schema = "metaclaw.bfq790-rf-spec/2".into();
        assert!(prepare(&x).is_err());
        let mut x = good.clone();
        x.periodic_grid_policy = None;
        assert!(prepare(&x).is_err());
        let mut x = good.clone();
        x.periodic_grid_policy = Some(PeriodicGridPolicy::LiteralIso20To24Base1024V1);
        assert!(prepare(&x).is_err());
        let mut x = good.clone();
        x.finite_spectral_reference = None;
        assert!(prepare(&x).is_err());
        let mut x = good;
        x.stage = Stage::HbScreen;
        assert!(prepare(&x).is_err());
    }
}
