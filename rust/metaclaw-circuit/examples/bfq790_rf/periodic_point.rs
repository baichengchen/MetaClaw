//! Source-bound periodic validation of a previously solved HB point; no HB rerun.
use super::*;
use metaclaw_circuit::{characterization::terminations::TerminatedModel, network::ScaledModel};
use std::{io::Write, path::PathBuf};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct References {
    spec: PathBuf,
    accepted_spec: PathBuf,
    accepted_result: PathBuf,
    accepted_readback: PathBuf,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Staged {
    schema: String,
    references: References,
    source_binding: Value,
}
struct Bound {
    target: Spec,
    request: job::Request,
    base: Bfq790Amplifier,
    refined: ch::refinement::RefinedSolution,
    physical_source: Vec<job::Coefficient>,
    source_binding: Value,
    hb_proof: Value,
}
fn validate_grid_version(staged: &Staged) -> Result<()> {
    if staged.schema.ends_with("/2")
        || staged.schema.ends_with("/3")
        || !staged.source_binding["spec"]["periodic_grid_policy"].is_null()
    {
        let declared: Spec = serde_json::from_value(staged.source_binding["spec"].clone())
            .map_err(|e| invalid(&e.to_string()))?;
        drive_grid::validate(&declared)?;
        if staged.schema != drive_grid::periodic_input_schema(&declared) {
            return Err(invalid(
                "periodic input version differs from explicit grid policy",
            ));
        }
    }
    Ok(())
}
fn parse_spec(path: &Path) -> Result<Spec> {
    serde_json::from_value(role_json::read(path, role_json::Role::Input)?)
        .map_err(|e| invalid(&e.to_string()))
}
fn same_bytes(a: &Path, b: &Path, role: role_json::Role) -> Result<()> {
    // Enforce the role before allocating either byte buffer.
    let _ = role_json::read(a, role)?;
    let _ = role_json::read(b, role)?;
    if fs::read(a).map_err(|e| invalid(&e.to_string()))?
        != fs::read(b).map_err(|e| invalid(&e.to_string()))?
    {
        return Err(invalid(
            "original closed-producer and retained bytes differ",
        ));
    }
    Ok(())
}
fn target_matches_accepted(target: &Spec, accepted: &Spec) -> Result<()> {
    drive_grid::validate(target)?;
    if !drive_grid::is_periodic_point(target)
        || accepted.stage != Stage::HbScreen
        || if drive_grid::is_lower_periodic_point(target) {
            accepted.schema != "metaclaw.bfq790-rf-spec/1"
                || accepted.drive_grid_policy.is_some()
                || accepted.drive_peaks_v.len() != 1
                || drive_grid::lower_refinement(accepted.drive_peaks_v[0])
                    != Some(accepted.refinement_policy)
        } else {
            accepted.drive_grid_policy != Some(drive_grid::DriveGridPolicy::LiteralIso20To24V1)
        }
    {
        return Err(invalid(
            "typed periodic point and original accepted fixed-grid HB spec",
        ));
    }
    let mut expected = accepted.clone();
    expected.stage = Stage::PublicSmoke;
    expected.drive_grid_policy = if drive_grid::is_lower_periodic_point(target) {
        expected.schema = "metaclaw.bfq790-rf-spec/3".into();
        Some(drive_grid::DriveGridPolicy::LiteralIso04To12PssV1)
    } else {
        Some(drive_grid::DriveGridPolicy::LiteralIso20To24PssV1)
    };
    expected.initial_fourier_guess = None;
    expected.finite_spectral_reference = target.finite_spectral_reference.clone();
    expected.periodic_grid_policy = target.periodic_grid_policy;
    if serde_json::to_value(expected).map_err(|_| Error::NonFinite)?
        != serde_json::to_value(target).map_err(|_| Error::NonFinite)?
    {
        return Err(invalid(
            "periodic target differs from exact accepted HB point/recipe/DC binding",
        ));
    }
    Ok(())
}
fn bind(r: &References, failure_dir: &Path) -> Result<Bound> {
    let target = parse_spec(&r.spec)?;
    let accepted = parse_spec(&r.accepted_spec)?;
    target_matches_accepted(&target, &accepted)?;
    let input = r
        .accepted_result
        .parent()
        .ok_or(Error::Dimension)?
        .join("input.json");
    let actual = role_json::read(&input, role_json::Role::Input)?;
    verify_hb_input(&accepted, &actual)?;
    let old_proof = role_json::read(&r.accepted_readback, role_json::Role::Result)?;
    let original_closed_paths = old_proof["source_paths"].clone();
    for (key, retained, role) in [
        ("spec", r.accepted_spec.as_path(), role_json::Role::Input),
        ("actualworkerinput", input.as_path(), role_json::Role::Input),
        (
            "result",
            r.accepted_result.as_path(),
            role_json::Role::Result,
        ),
    ] {
        let original = old_proof["source_paths"][key]
            .as_str()
            .ok_or_else(|| invalid("original actual closed-producer provenance"))?;
        same_bytes(Path::new(original), retained, role)?;
    }
    let fresh = readback_files(&r.accepted_spec, &r.accepted_result, failure_dir)?;
    let mut before = old_proof;
    let mut after = fresh.clone();
    before
        .as_object_mut()
        .ok_or(Error::Dimension)?
        .remove("source_paths");
    after
        .as_object_mut()
        .ok_or(Error::Dimension)?
        .remove("source_paths");
    if before != after {
        return Err(invalid(
            "saved accepted readback differs from complete fresh qualification",
        ));
    }
    let raw = role_json::read(&r.accepted_result, role_json::Role::Result)?;
    let refined: ch::refinement::RefinedSolution =
        serde_json::from_value(raw["result"]["numerical"].clone())
            .map_err(|e| invalid(&e.to_string()))?;
    if refined.reports.len() != 4
        || refined
            .reports
            .iter()
            .any(|r| r.failure.is_some() || r.solution.is_none())
        || serde_json::to_value(&refined.spectrum).map_err(|_| Error::NonFinite)?
            != serde_json::to_value(
                &refined.reports[3]
                    .solution
                    .as_ref()
                    .ok_or(Error::Dimension)?
                    .spectrum,
            )
            .map_err(|_| Error::NonFinite)?
    {
        return Err(invalid("complete actual four-report highest HB spectrum"));
    }
    let actual: job::Request =
        serde_json::from_value(actual).map_err(|e| invalid(&e.to_string()))?;
    let job::Analysis::HbRefined {
        source: physical_source,
        ..
    } = actual.analysis
    else {
        return Err(invalid("accepted typed refined HB source"));
    };
    let (request, mapping, base) = prepare(&target)?;
    if actual.state_scales != request.state_scales
        || actual.equation_scales != request.equation_scales
    {
        return Err(invalid(
            "unchanged physical HB/PSS state and equation coordinates",
        ));
    }
    let source_binding = json!({
        "spec":role_json::read(&r.spec,role_json::Role::Input)?,
        "request":request,"base_Norton":mapping["base_Norton"],"voltage_form":mapping["voltage_form"],
        "accepted_references":r,"original_closed_producer_source_paths":original_closed_paths,
        "accepted_HB_lattice":refined.lattice,"same_complete_33_coordinates":true,
        "initialization":if drive_grid::is_lower_periodic_point(&target){"actual original per-point retained/AFT8 fullstate spectrum evaluated at phase0 by existing orbit_check; no DC/HB rerun"}else{"actual accepted highest1023/AFT8 fullstate spectrum evaluated at phase0 by existing orbit_check; no DC/HB rerun"},
        "source_contract":drive_grid::contract(&target)?
    });
    Ok(Bound {
        target,
        request,
        base,
        refined,
        physical_source,
        source_binding,
        hb_proof: fresh,
    })
}
fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| invalid(&e.to_string()))?;
    f.write_all(bytes)
        .and_then(|_| f.sync_all())
        .map_err(|e| invalid(&e.to_string()))
}
pub fn stage(
    spec: &Path,
    accepted_spec: &Path,
    result: &Path,
    proof: &Path,
    dir: &Path,
) -> Result<()> {
    fs::create_dir(dir).map_err(|e| invalid(&e.to_string()))?;
    let references = References {
        spec: spec.into(),
        accepted_spec: accepted_spec.into(),
        accepted_result: result.into(),
        accepted_readback: proof.into(),
    };
    let bound = bind(&references, dir)?;
    let staged = Staged {
        schema: drive_grid::periodic_input_schema(&bound.target).into(),
        references,
        source_binding: bound.source_binding,
    };
    let bytes = serde_json::to_vec_pretty(&staged).map_err(|_| Error::NonFinite)?;
    if bytes.len() > 4 * 1024 * 1024 {
        return Err(Error::Budget);
    }
    write_new(&dir.join("BOUND_PSS_INPUT.json"), &bytes)?;
    write_new(&dir.join("PREPARATION.json"),&serde_json::to_vec_pretty(&json!({"schema":"metaclaw.bfq790-periodic-stage/1","no_PSS_HB_DC_solve_executed":true,"full_accepted_HB_requalified":true,"input_bytes":bytes.len(),"PSS_native_silicon_qualified":false})).map_err(|_|Error::NonFinite)?)
}
fn source_spectrum(
    coefficients: &[job::Coefficient],
    l: &hb::Lattice,
    scaled: &impl DaeModel,
    equation_scales: &[f64],
    limits: &hb::AcceleratedLimits,
) -> Result<hb::Spectrum> {
    let mut source = hb::Spectrum::zeros_accelerated(scaled.dimension(), l, limits)?;
    for c in coefficients {
        let scale = *equation_scales.get(c.equation).ok_or(Error::Dimension)?;
        source.set_accelerated(
            l,
            limits,
            c.equation,
            &c.mode,
            hb::Fourier {
                re: c.re / scale,
                im: c.im / scale,
            },
        )?;
    }
    Ok(source)
}
fn lift(
    base: &Bfq790Amplifier,
    state: &[f64],
    scales: &[f64],
    time: f64,
    period: f64,
    peak: f64,
) -> Result<Vec<f64>> {
    if state.len() != 33
        || scales.len() != 33
        || state.iter().any(|x| !x.is_finite())
        || scales.iter().any(|x| !x.is_finite() || *x <= 0.)
        || !time.is_finite()
        || !period.is_finite()
        || period <= 0.
        || !peak.is_finite()
    {
        return Err(Error::Dimension);
    }
    let physical = state
        .iter()
        .zip(scales)
        .map(|(x, s)| x * s)
        .collect::<Vec<_>>();
    let vth = peak * (std::f64::consts::TAU * time / period).cos();
    let vin = base.source_port.voltage(&physical)?;
    let (_, embedding) = base.network.with_added_nodes(1)?;
    let mut result = embedding.extend(&physical, &[vth])?;
    result.push(-(vth - vin) / base.recipe.source_ohms);
    if result.len() != 35 || result.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(result)
}
fn lifted_orbits(
    base: &Bfq790Amplifier,
    orbits: &[periodic::PeriodicOrbit],
    scales: &[f64],
    peak: f64,
    expected_grids: [usize; 3],
) -> Result<Value> {
    let mut rows = Vec::new();
    for orbit in orbits {
        let t = &orbit.trajectory;
        let gamma = t
            .method
            .stage_fraction()
            .ok_or_else(|| invalid("actual TR stage fraction"))?;
        let steps = t.states.len().checked_sub(1).ok_or(Error::Dimension)?;
        if !expected_grids.contains(&steps)
            || t.start_time_s != 0.
            || t.step_s != orbit.period_s / steps as f64
            || t.stage_states.len() != steps
        {
            return Err(Error::Dimension);
        }
        let states = t
            .states
            .iter()
            .enumerate()
            .map(|(i, x)| {
                lift(
                    base,
                    x,
                    scales,
                    t.start_time_s + i as f64 * t.step_s,
                    orbit.period_s,
                    peak,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let stages = t
            .stage_states
            .iter()
            .enumerate()
            .map(|(i, x)| {
                lift(
                    base,
                    x,
                    scales,
                    t.start_time_s + (i as f64 + gamma) * t.step_s,
                    orbit.period_s,
                    peak,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        rows.push(json!({"method":t.method,"start_time_s":t.start_time_s,"step_s":t.step_s,"stage_fraction":gamma,"states":states,"stage_states":stages}));
    }
    Ok(json!(rows))
}
pub fn execute(input: &Path, dir: &Path) -> Result<()> {
    execute_inner(input, dir, None)
}
pub fn execute_diagnostic(input: &Path, dir: &Path) -> Result<()> {
    let session =
        metaclaw_circuit::numerics::diagnostics::DiagnosticSession::new(33, Default::default())?;
    execute_inner(input, dir, Some(&session))
}
fn execute_inner(
    input: &Path,
    dir: &Path,
    diagnostics: Option<&metaclaw_circuit::numerics::diagnostics::DiagnosticSession>,
) -> Result<()> {
    fs::create_dir(dir).map_err(|e| invalid(&e.to_string()))?;
    let files = diagnostics
        .map(|_| periodic_diagnostics::Files::new(dir))
        .transpose()?;
    let diagnostic_status = std::cell::RefCell::new(None::<periodic_diagnostics::Status>);
    let output_version = std::cell::Cell::new(1u8);
    let outcome = (|| -> Result<()> {
        let staged: Staged =
            serde_json::from_value(role_json::read(input, role_json::Role::Input)?)
                .map_err(|e| invalid(&e.to_string()))?;
        if ![
            "metaclaw.bfq790-periodic-from-accepted-hb/1",
            "metaclaw.bfq790-periodic-from-accepted-hb/2",
            "metaclaw.bfq790-periodic-from-accepted-hb/3",
        ]
        .contains(&staged.schema.as_str())
        {
            return Err(invalid("explicit accepted-HB periodic input version"));
        }
        validate_grid_version(&staged)?;
        let bound = bind(&staged.references, dir)?;
        if staged.schema != drive_grid::periodic_input_schema(&bound.target) {
            return Err(invalid(
                "periodic input version differs from explicit grid policy",
            ));
        }
        output_version.set(if drive_grid::is_lower_periodic_point(&bound.target) {
            3
        } else if bound.target.periodic_grid_policy.is_some() {
            2
        } else {
            1
        });
        if bound.source_binding != staged.source_binding {
            return Err(invalid("staged source binding changed before PSS"));
        }
        let job::Analysis::PowerCharacterization { request: public } = bound.request.analysis
        else {
            return Err(Error::Dimension);
        };
        if public.terminations.len() != 1 || public.input_per_tone_dbm.len() != 1 {
            return Err(Error::Dimension);
        }
        let model = audit::Audited::new(bound.base, bound.target.drive_peaks_v[0])?;
        *model.profile.borrow_mut() = Some(profile::OperationProfile::default());
        let case = &public.terminations[0];
        let terminated = TerminatedModel {
            circuit: &model,
            source: &case.source,
            load: &case.load,
        };
        let (state_scales, equation_scales) = terminated.extend_scales(
            &public.state_scales,
            &public.equation_scales,
            public.termination_current_scale_a,
            public.termination_voltage_scale_v,
        )?;
        if state_scales != public.state_scales
            || equation_scales != public.equation_scales
            || terminated.dimension() != 33
        {
            return Err(invalid("resistive Norton terminations add no hidden state"));
        }
        let scaled = ScaledModel {
            model: terminated,
            state_scales,
            equation_scales,
        };
        scaled.validate()?;
        let source = source_spectrum(
            &bound.physical_source,
            &bound.refined.lattice,
            &scaled,
            &scaled.equation_scales,
            &public.controls.harmonic_balance.limits,
        )?;
        let started = std::time::Instant::now();
        let periodic_outcome = if let Some(session) = diagnostics {
            ch::readback::check_periodic_from_harmonic_solution_observed(
                ch::readback::HarmonicPeriodicInput {
                    model: &scaled,
                    source: &source,
                    solved: &bound.refined,
                    load: &case.load,
                    tones: &public.tones,
                    physical_state_scales: &scaled.state_scales,
                    controls: &public.controls,
                },
                session,
            )
        } else {
            ch::readback::check_periodic_from_harmonic_solution(
                &scaled,
                &source,
                &bound.refined,
                &case.load,
                &public.tones,
                &scaled.state_scales,
                &public.controls,
            )
        };
        let periodic_outcome = if let (Some(session), Some(files)) = (diagnostics, files.as_ref()) {
            let primary = periodic_outcome.as_ref().err().and_then(|e| {
                metaclaw_circuit::numerics::diagnostics::ErrorEvidence::bounded(e).ok()
            });
            let profile = model.profile.borrow();
            let fresh = model.fresh.borrow();
            let witness = periodic_diagnostics::ProfileWitness {
                schema: periodic_diagnostics::PROFILE_SCHEMA,
                source_binding: Some(&bound.source_binding),
                operation_profile: profile.as_ref(),
                last_admission_context: profile.as_ref().and_then(|p| p.last_admission_context()),
                fresh_initialization_c_g: &fresh,
                primary_math_error: primary.as_ref(),
                missing_profile_is_unobserved: profile.is_none(),
            };
            let status = files.capture(session, &witness);
            let out = periodic_diagnostics::preserve_primary(periodic_outcome, &status);
            *diagnostic_status.borrow_mut() = Some(status);
            out
        } else {
            periodic_outcome
        };
        let (evidence, orbits) = periodic_outcome?;
        let expected_grids = drive_grid::periodic_grids(&bound.target);
        let pss_wall_s = started.elapsed().as_secs_f64();
        if orbits.len() != 3
            || evidence.steps != expected_grids
            || expected_grids.iter().any(|n| {
                !model.fresh.borrow().iter().any(|x| {
                    x["context"]["steps"]
                        .as_u64()
                        .and_then(|x| usize::try_from(x).ok())
                        == Some(*n)
                })
            })
        {
            return Err(invalid(
                "actual three-grid fresh C/G and endpoint/stage trajectories",
            ));
        }
        let physical = lifted_orbits(
            &model.circuit,
            &orbits,
            &scaled.state_scales,
            bound.target.drive_peaks_v[0],
            expected_grids,
        )?;
        let trajectory = json!({"schema":format!("metaclaw.bfq790-accepted-hb-pss-trajectories/{}",output_version.get()),"source_binding":bound.source_binding,"physical_state_scales":scaled.state_scales,"physical_equation_scales":scaled.equation_scales,"scaled_orbits":orbits,"physical35_orbits":physical,"physical35_mapping":"known Vrf; I_Vrf=-(Vrf-RFin)/Rs; all33 actual shared states via actual StateEmbedding","source_phase_rad":0.,"independent35solve_claim":false,"native_silicon_qualified":false});
        let result = json!({"schema":format!("metaclaw.bfq790-periodic-from-accepted-hb-result/{}",output_version.get()),"status":"FINITE_PERIODIC_GATES_PASS","source_binding":trajectory["source_binding"],"entry":"characterization::readback::check_periodic_from_harmonic_solution -> unchanged orbit_check","orbit_evidence":evidence,"actual_dimension":33,"physical_voltage_form_dimension":35,"actual_PSS_wall_s":pss_wall_s,"fresh_initialization_C_G":*model.fresh.borrow(),"operation_profile":*model.profile.borrow(),"accepted_four_HB_proof":bound.hb_proof,"no_HB_or_DC_solve_executed":true,"full3grid_trajectories":"PSS_TRAJECTORIES.json","finite_numerical_periodic_gates_passed":true,"original19family_PSS_qualified":false,"native_qualified":false,"silicon_qualified":false,"continuous_infinite_tail_proved":false});
        let tb = serde_json::to_vec_pretty(&trajectory).map_err(|_| Error::NonFinite)?;
        let rb = serde_json::to_vec_pretty(&result).map_err(|_| Error::NonFinite)?;
        if tb.len().checked_add(rb.len()).is_none_or(|n| {
            n > if diagnostics.is_some() {
                112 * 1024 * 1024
            } else {
                120 * 1024 * 1024
            }
        }) {
            return Err(Error::Budget);
        }
        write_new(&dir.join("PSS_TRAJECTORIES.json"), &tb)?;
        write_new(&dir.join("result.json"), &rb)
    })();
    if let Err(e) = &outcome {
        if diagnostic_status.borrow().is_none()
            && let (Some(session), Some(files)) = (diagnostics, files.as_ref())
        {
            let primary = metaclaw_circuit::numerics::diagnostics::ErrorEvidence::bounded(e).ok();
            let witness = periodic_diagnostics::ProfileWitness {
                schema: periodic_diagnostics::PROFILE_SCHEMA,
                source_binding: None,
                operation_profile: None,
                last_admission_context: None,
                fresh_initialization_c_g: &[],
                primary_math_error: primary.as_ref(),
                missing_profile_is_unobserved: true,
            };
            *diagnostic_status.borrow_mut() = Some(files.capture(session, &witness));
        }
        let mut failure = json!({"schema":format!("metaclaw.bfq790-periodic-from-accepted-hb-result/{}",output_version.get()),"status":"failed","stage":"periodic_from_accepted_HB","error":format!("{e:?}"),"classification":rejection(e,"scientific_qualification"),"finite_numerical_periodic_gates_passed":false,"native_silicon_qualified":false});
        if let Some(status) = diagnostic_status.borrow().as_ref() {
            failure["diagnostic_status"] =
                serde_json::to_value(status).map_err(|_| Error::NonFinite)?;
            failure["diagnostic_files"] =
                json!(["NEWTON_DIAGNOSTICS.json", "FAILURE_OR_SUCCESS_PROFILE.json"]);
        }
        let written = write_new(
            &dir.join("failure.json"),
            &serde_json::to_vec_pretty(&failure).map_err(|_| Error::NonFinite)?,
        );
        if diagnostics.is_none() {
            written?;
        } else if let Err(io) = written {
            eprintln!(
                "diagnostic failure publication refused: {io}; original mathematical error remains: {e:?}"
            );
        }
    }
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pair(peak: f64) -> (Spec, Spec) {
        let mut hb = crate::tests::spec(
            Bfq790CompatibilityProfile::LiteralCommittee12,
            ThermalProfile::Isothermal,
        );
        hb.recipe.vbb_v = 0.78;
        let voltage = hb.recipe.build().unwrap().voltage_form().unwrap();
        hb.qualified_dc_voltage_state = voltage.initial_state.clone();
        hb.qualified_dc_voltage_binding = serde_json::to_value(voltage).unwrap();
        hb.schema = "metaclaw.bfq790-rf-spec/2".into();
        hb.stage = Stage::HbScreen;
        hb.drive_grid_policy = Some(drive_grid::DriveGridPolicy::LiteralIso20To24V1);
        hb.drive_peaks_v = vec![peak];
        hb.refinement_policy = RefinementPolicy::Higher511To1023;
        hb.krylov_budget = Some(KrylovBudget {
            restart: 60,
            maximum_iterations: 960,
        });
        let mut pss = hb.clone();
        pss.stage = Stage::PublicSmoke;
        pss.drive_grid_policy = Some(drive_grid::DriveGridPolicy::LiteralIso20To24PssV1);
        pss.finite_spectral_reference = Some(
            metaclaw_circuit::periodic_spectral::FiniteSpectralControls {
                reported_modes: (1..=19).map(|h| vec![h]).collect(),
                maximum_audit_samples: 65536,
                maximum_audit_workspace_bytes: 512 * 1024 * 1024,
            },
        );
        (hb, pss)
    }
    fn near(a: &[f64], b: &[f64], floor: f64) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!(
                (x - y).abs() <= floor + 2e-13 * x.abs().max(y.abs()),
                "{x} versus{y}"
            );
        }
    }
    #[test]
    fn named_periodic_points_prepare_without_solving_and_refuse_unbound_controls() {
        for peak in [0.20, 0.22, 0.24] {
            let (h, p) = pair(peak);
            target_matches_accepted(&p, &h).unwrap();
            let (q, b, _) = prepare(&p).unwrap();
            assert!(matches!(
                q.analysis,
                job::Analysis::PowerCharacterization { .. }
            ));
            assert_eq!(b["qf_evaluated_during_preparation"], false);
            assert_eq!(b["source_contract"]["point_source_peak_v"], peak);
        }
        let (h, p) = pair(0.24);
        for peak in [0.18, 0.21, 0.25] {
            let mut wrong = p.clone();
            wrong.drive_peaks_v = vec![peak];
            assert!(prepare(&wrong).is_err());
        }
        let mut wrong = p.clone();
        wrong.recipe.vbb_v = 0.77;
        assert!(prepare(&wrong).is_err());
        let mut wrong = p.clone();
        wrong.recipe.compatibility_profile = Bfq790CompatibilityProfile::Ngspice44EffectiveV1;
        assert!(prepare(&wrong).is_err());
        let mut wrong = p.clone();
        wrong.recipe.thermal_profile = ThermalProfile::SelfHeatingCard2015;
        assert!(prepare(&wrong).is_err());
        let mut wrong = p.clone();
        wrong.finite_spectral_reference = None;
        assert!(prepare(&wrong).is_err());
        let mut wrong = p.clone();
        wrong
            .finite_spectral_reference
            .as_mut()
            .unwrap()
            .reported_modes
            .pop();
        assert!(prepare(&wrong).is_err());
        let mut wrong = p.clone();
        wrong
            .finite_spectral_reference
            .as_mut()
            .unwrap()
            .maximum_audit_samples = 32768;
        assert!(prepare(&wrong).is_err());
        let mut wrong = p.clone();
        wrong.stage = Stage::PublicFamily;
        assert!(prepare(&wrong).is_err());
        let mut wrong = p.clone();
        wrong.provenance = json!({"forgedaccepted":true});
        assert!(target_matches_accepted(&wrong, &h).is_err());
        let mut wrong = p;
        wrong.drive_peaks_v = vec![0.22];
        assert!(target_matches_accepted(&wrong, &h).is_err());
    }
    #[test]
    fn accepted_hb_and_public_terminated_network_have_same_q_f_j_and_hooks() {
        let (h, p) = pair(0.24);
        let (hq, _, _) = prepare(&h).unwrap();
        let (pq, _, base) = prepare(&p).unwrap();
        let job::Analysis::PowerCharacterization { request: public } = pq.analysis else {
            panic!()
        };
        let case = &public.terminations[0];
        let terminated = TerminatedModel {
            circuit: &base.network,
            source: &case.source,
            load: &case.load,
        };
        let job::Analysis::HbRefined {
            initial_physical_state,
            ..
        } = hq.analysis
        else {
            panic!()
        };
        for delta in [0., 1e-4, -1e-4] {
            let mut x = initial_physical_state.clone();
            x[base.source_port.positive] += delta;
            x[base.load_port.positive] -= delta / 2.;
            let mut a = vec![0.; 33];
            let mut b = a.clone();
            hq.network.charge(&x, &mut a).unwrap();
            terminated.charge(&x, &mut b).unwrap();
            near(&a, &b, 1e-27);
            hq.network.current(&x, &mut a).unwrap();
            terminated.current(&x, &mut b).unwrap();
            near(&a, &b, 1e-15);
            let ja = metaclaw_circuit::derivatives::dense_jacobians(&hq.network, &x, 1e-6).unwrap();
            let jb = metaclaw_circuit::derivatives::dense_jacobians(&terminated, &x, 1e-6).unwrap();
            near(ja.charge.as_slice(), jb.charge.as_slice(), 1e-25);
            near(ja.current.as_slice(), jb.current.as_slice(), 1e-13);
            let pa = hq.network.linear_state_probes().unwrap();
            let pb = terminated.linear_state_probes().unwrap();
            assert_eq!(pa, pb);
            let values = pa
                .iter()
                .map(|p| p.evaluate(&x).unwrap())
                .collect::<Vec<f64>>();
            hq.network.current_with_probes(&x, &values, &mut a).unwrap();
            terminated.current_with_probes(&x, &values, &mut b).unwrap();
            near(&a, &b, 1e-15);
            hq.network
                .charge_increment(&initial_physical_state, &x, &mut a)
                .unwrap();
            terminated
                .charge_increment(&initial_physical_state, &x, &mut b)
                .unwrap();
            near(&a, &b, 1e-27);
            assert_eq!(
                hq.network
                    .nonlinear_charge_remainder(&initial_physical_state, &x, &mut a)
                    .unwrap(),
                terminated
                    .nonlinear_charge_remainder(&initial_physical_state, &x, &mut b)
                    .unwrap()
            );
            near(&a, &b, 1e-27);
            let ga = hq
                .network
                .analytic_jacobian_with_probes(&x, &values)
                .unwrap()
                .unwrap();
            let gb = terminated
                .analytic_jacobian_with_probes(&x, &values)
                .unwrap()
                .unwrap();
            let direction = (0..33)
                .map(|i| if i % 2 == 0 { 0.1 } else { -0.05 })
                .collect::<Vec<_>>();
            let da = metaclaw_circuit::derivatives::apply_entries(&ga, &direction).unwrap();
            let db = metaclaw_circuit::derivatives::apply_entries(&gb, &direction).unwrap();
            near(&da.charge, &db.charge, 1e-25);
            near(&da.current, &db.current, 1e-13);
            assert_eq!(
                hq.network.admit_frequencies(&[0., 2e6, 2.046e9]).is_ok(),
                terminated.admit_frequencies(&[0., 2e6, 2.046e9]).is_ok()
            );
            assert!(
                hq.network.admit_frequencies(&[6.1e9]).is_err()
                    && terminated.admit_frequencies(&[6.1e9]).is_err()
            );
            assert!(
                hq.network.admit_time_domain().is_err() && terminated.admit_time_domain().is_err()
            );
            assert!(hq.network.admit_envelope().is_err() && terminated.admit_envelope().is_err());
        }
    }
    #[test]
    fn finite_periodic_hook_context_and_actual_audit_forecast_match_hb_network() {
        let (h, p) = pair(0.24);
        let (hq, _, _) = prepare(&h).unwrap();
        let (pq, _, base) = prepare(&p).unwrap();
        let job::Analysis::PowerCharacterization { request: public } = pq.analysis else {
            panic!()
        };
        let case = &public.terminations[0];
        let terminated = TerminatedModel {
            circuit: &base.network,
            source: &case.source,
            load: &case.load,
        };
        let job::Analysis::HbRefined {
            source: physical_source,
            ..
        } = hq.analysis
        else {
            panic!()
        };
        let a = ScaledModel {
            model: hq.network.clone(),
            state_scales: public.state_scales.clone(),
            equation_scales: public.equation_scales.clone(),
        };
        let b = ScaledModel {
            model: terminated,
            state_scales: public.state_scales.clone(),
            equation_scales: public.equation_scales.clone(),
        };
        let lattice = hb::Lattice::new_accelerated(
            vec![2e6],
            vec![1023],
            8,
            &public.controls.harmonic_balance.limits,
        )
        .unwrap();
        let spectrum = source_spectrum(
            &physical_source,
            &lattice,
            &b,
            &public.equation_scales,
            &public.controls.harmonic_balance.limits,
        )
        .unwrap();
        let ca = metaclaw_circuit::periodic_spectral::BoundPeriodicSource::from_hb(
            &a,
            &lattice,
            &spectrum,
            5e-7,
            512,
            &public.controls.orbit.time,
            *public
                .controls
                .orbit
                .finite_spectral_reference
                .clone()
                .unwrap(),
        )
        .unwrap();
        let cb = metaclaw_circuit::periodic_spectral::BoundPeriodicSource::from_hb(
            &b,
            &lattice,
            &spectrum,
            5e-7,
            512,
            &public.controls.orbit.time,
            *public
                .controls
                .orbit
                .finite_spectral_reference
                .clone()
                .unwrap(),
        )
        .unwrap();
        // Both physical operators agree, while the exact assembly records must
        // remain distinct: stamped resistors versus explicit terminations.
        let mut physical_a = ca.binding().clone();
        let mut physical_b = cb.binding().clone();
        assert_ne!(
            physical_a.expected_model_contracts,
            physical_b.expected_model_contracts
        );
        let common = physical_a
            .expected_model_contracts
            .iter()
            .filter(|x| physical_b.expected_model_contracts.contains(x))
            .count();
        assert_eq!(
            common, 2,
            "same complete device/parameters and coordinate scales"
        );
        assert!(
            physical_b
                .expected_model_contracts
                .iter()
                .any(|x| x.model_identity == "exact-source-load-passive-terminations")
        );
        physical_a.expected_model_contracts.clear();
        physical_b.expected_model_contracts.clear();
        assert_eq!(physical_a, physical_b);
        assert_eq!(
            metaclaw_circuit::periodic_spectral::audit_grid_size(ca.binding(), 6e9).unwrap(),
            (32768, 423624704)
        );
        for steps in [512, 1024, 2048] {
            for purpose in [
                metaclaw_circuit::PeriodicPurpose::DrivenShooting,
                metaclaw_circuit::PeriodicPurpose::Variational,
                metaclaw_circuit::PeriodicPurpose::Floquet,
            ] {
                let context = metaclaw_circuit::PeriodicReferenceContext {
                    start_time_s: 0.,
                    period_s: 5e-7,
                    steps,
                    method: periodic::IntegrationMethod::ConstrainedTrBdf2,
                    purpose,
                    physical_spectral: Some(Box::new(ca.binding().clone())),
                };
                assert_eq!(
                    a.admit_periodic_reference(&context)
                        .unwrap()
                        .unwrap()
                        .model_contracts,
                    ca.binding().expected_model_contracts
                );
                assert_ne!(
                    b.admit_periodic_reference(&context)
                        .unwrap()
                        .unwrap()
                        .model_contracts,
                    ca.binding().expected_model_contracts
                );
                let mut context_b = context;
                context_b.physical_spectral = Some(Box::new(cb.binding().clone()));
                assert_eq!(
                    b.admit_periodic_reference(&context_b)
                        .unwrap()
                        .unwrap()
                        .model_contracts,
                    cb.binding().expected_model_contracts
                );
                assert_ne!(
                    a.admit_periodic_reference(&context_b)
                        .unwrap()
                        .unwrap()
                        .model_contracts,
                    cb.binding().expected_model_contracts
                );
            }
        }
        let mut shooting = periodic::ShootingOptions::with_scales(vec![1.; 33]);
        shooting.time = public.controls.orbit.time.clone();
        let wrong_a = periodic::driven_pss(&a, &cb, &[0.; 33], 5e-7, 512, &shooting).unwrap_err();
        let wrong_b = periodic::driven_pss(&b, &ca, &[0.; 33], 5e-7, 512, &shooting).unwrap_err();
        for error in [wrong_a, wrong_b] {
            assert!(matches!(error,Error::Unsupported(s)if s=="stale bound periodic source/model"));
        }
    }
    #[test]
    fn all33_coordinates_map_to35_at_endpoints_and_actual_tr_stages_with_source_sign() {
        let (_, p) = pair(0.24);
        let (_, _, base) = prepare(&p).unwrap();
        let scales = base.state_scales.clone();
        let (_, embedding) = base.network.with_added_nodes(1).unwrap();
        let period = 5e-7;
        let gamma = periodic::IntegrationMethod::ConstrainedTrBdf2
            .stage_fraction()
            .unwrap();
        for phase in [0., 0.25, 0.5, 1., gamma / 512., (73. + gamma) / 1024.] {
            let time = phase * period;
            let x = (0..33).map(|i| (i + 1) as f64 * 0.001).collect::<Vec<_>>();
            let mapped = lift(&base, &x, &scales, time, period, 0.24).unwrap();
            assert_eq!(mapped.len(), 35);
            for i in 0..33 {
                assert_eq!(mapped[embedding.map_state(i).unwrap()], x[i] * scales[i]);
            }
            let source = 0.24 * (std::f64::consts::TAU * time / period).cos();
            assert_eq!(mapped[base.network.node_count], source);
            let vin = base
                .source_port
                .voltage(
                    &x.iter()
                        .zip(&scales)
                        .map(|(x, s)| x * s)
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            assert_eq!(mapped[34], -(source - vin) / 50.);
        }
        assert!(lift(&base, &[0.; 32], &scales, 0., period, 0.24).is_err());
        let mut wrong = scales;
        wrong[0] = f64::NAN;
        assert!(lift(&base, &[0.; 33], &wrong, 0., period, 0.24).is_err());
    }
    #[test]
    fn explicit_finer_grid_changes_only_numerical_density_and_preserves_default_json() {
        let (accepted, old) = pair(0.24);
        let old_json = serde_json::to_string(&old).unwrap();
        assert!(!old_json.contains("periodic_grid_policy"));
        let mut finer = old.clone();
        finer.periodic_grid_policy =
            Some(drive_grid::PeriodicGridPolicy::LiteralIso20To24Base1024V1);
        target_matches_accepted(&finer, &accepted).unwrap();
        let (a, _, _) = prepare(&old).unwrap();
        let (b, meta, _) = prepare(&finer).unwrap();
        let original = serde_json::to_value(a).unwrap();
        let mut new = serde_json::to_value(b).unwrap();
        assert_eq!(
            new["analysis"]["request"]["controls"]["orbit"]["base_steps"],
            1024
        );
        new["analysis"]["request"]["controls"]["orbit"]["base_steps"] = json!(512);
        assert_eq!(new, original);
        assert_eq!(meta["qf_evaluated_during_preparation"], false);
        assert_eq!(drive_grid::periodic_grids(&finer), [1024, 2048, 4096]);
        assert_eq!(serde_json::to_string(&old).unwrap(), old_json);
        let unknown = old_json.replace(
            "\"stage\":",
            "\"periodic_grid_policy\":\"unknown\",\"stage\":",
        );
        assert!(serde_json::from_str::<Spec>(&unknown).is_err());
        for peak in [0.20, 0.22] {
            let (h, mut x) = pair(peak);
            x.periodic_grid_policy = finer.periodic_grid_policy;
            target_matches_accepted(&x, &h).unwrap();
            assert!(prepare(&x).is_ok());
        }
        for peak in [0.18, 0.21, 0.25] {
            let (_, mut x) = pair(peak);
            x.periodic_grid_policy = finer.periodic_grid_policy;
            assert!(prepare(&x).is_err());
        }
        let mut wrong = finer.clone();
        wrong.stage = Stage::HbScreen;
        assert!(prepare(&wrong).is_err());
        let mut wrong = finer.clone();
        wrong.recipe.vbb_v = 0.77;
        assert!(prepare(&wrong).is_err());
        let mut wrong = finer.clone();
        wrong.recipe.compatibility_profile = Bfq790CompatibilityProfile::Ngspice44EffectiveV1;
        assert!(prepare(&wrong).is_err());
        let mut staged = Staged {
            schema: drive_grid::periodic_input_schema(&finer).into(),
            references: References {
                spec: "absent".into(),
                accepted_spec: "absent".into(),
                accepted_result: "absent".into(),
                accepted_readback: "absent".into(),
            },
            source_binding: json!({"spec":finer}),
        };
        validate_grid_version(&staged).unwrap();
        staged.schema = "metaclaw.bfq790-periodic-from-accepted-hb/1".into();
        assert!(validate_grid_version(&staged).is_err());
    }
    #[test]
    fn finer_full4096_endpoint_stage_phases_include_all35_coordinates() {
        let (_, mut spec) = pair(0.24);
        spec.periodic_grid_policy =
            Some(drive_grid::PeriodicGridPolicy::LiteralIso20To24Base1024V1);
        let (_, _, base) = prepare(&spec).unwrap();
        let gamma = 2. - 2f64.sqrt();
        let scales = base.state_scales.clone();
        let step = 5e-7 / 4096.;
        for index in [0, 73, 4095, 4096] {
            for fraction in [0., gamma] {
                if index == 4096 && fraction != 0. {
                    continue;
                }
                let t = (index as f64 + fraction) * step;
                let x = base
                    .initial_state
                    .iter()
                    .zip(&scales)
                    .map(|(x, s)| x / s)
                    .collect::<Vec<_>>();
                let physical = lift(&base, &x, &scales, t, 5e-7, 0.24).unwrap();
                assert_eq!(physical.len(), 35);
                let actual = 0.24 * (std::f64::consts::TAU * t / 5e-7).cos();
                let voltage = base.voltage_form().unwrap();
                assert_eq!(
                    physical[voltage.rf_source_voltage_node].to_bits(),
                    actual.to_bits()
                );
                let shared = x
                    .iter()
                    .zip(&scales)
                    .map(|(x, s)| x * s)
                    .collect::<Vec<_>>();
                let current = -(actual - base.source_port.voltage(&shared).unwrap())
                    / base.recipe.source_ohms;
                assert_eq!(
                    physical[voltage.rf_source_equation].to_bits(),
                    current.to_bits()
                );
                for i in 0..33 {
                    assert_eq!(
                        physical[if i >= voltage.rf_source_voltage_node {
                            i + 1
                        } else {
                            i
                        }]
                        .to_bits(),
                        (x[i] * scales[i]).to_bits()
                    );
                }
            }
        }
    }
    #[test]
    fn lower_point_target_binds_original_legacy_spec_and_refuses_stale_recipe_or_grid_version() {
        for (peak, policy) in [
            (0.04, RefinementPolicy::Legacy79To159),
            (0.08, RefinementPolicy::Higher255To511),
            (0.12, RefinementPolicy::Higher511To1023),
        ] {
            let (mut hb, mut target) = pair(0.20);
            hb.schema = "metaclaw.bfq790-rf-spec/1".into();
            hb.drive_grid_policy = None;
            hb.drive_peaks_v = vec![peak];
            hb.refinement_policy = policy;
            hb.krylov_budget = (peak == 0.12).then_some(KrylovBudget {
                restart: 60,
                maximum_iterations: 960,
            });
            target = Spec {
                schema: "metaclaw.bfq790-rf-spec/3".into(),
                stage: Stage::PublicSmoke,
                drive_grid_policy: Some(drive_grid::DriveGridPolicy::LiteralIso04To12PssV1),
                periodic_grid_policy: Some(
                    drive_grid::PeriodicGridPolicy::LiteralIso04To12Base1024V1,
                ),
                finite_spectral_reference: target.finite_spectral_reference,
                ..hb.clone()
            };
            target_matches_accepted(&target, &hb).unwrap();
            assert!(prepare(&target).is_ok());
            let mut wrong = hb.clone();
            wrong.recipe.vcc_v = 2.1;
            assert!(target_matches_accepted(&target, &wrong).is_err());
            let mut staged = Staged {
                schema: drive_grid::periodic_input_schema(&target).into(),
                references: References {
                    spec: "absent".into(),
                    accepted_spec: "absent".into(),
                    accepted_result: "absent".into(),
                    accepted_readback: "absent".into(),
                },
                source_binding: json!({"spec":target}),
            };
            validate_grid_version(&staged).unwrap();
            staged.schema = "metaclaw.bfq790-periodic-from-accepted-hb/2".into();
            assert!(validate_grid_version(&staged).is_err());
        }
    }
}
