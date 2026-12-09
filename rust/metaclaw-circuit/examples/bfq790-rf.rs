//! Explicit BFQ790 RF source preparation and one prospectively admitted public smoke.
use metaclaw_circuit::{
    DaeModel, Error, Result, characterization as ch, devices::vbic::standard::*, hb, job,
    numerics::NewtonOptions, periodic,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{fs, path::Path};
#[path = "bfq790_rf/audit.rs"]
mod audit;
#[path = "bfq790_rf/drive_grid.rs"]
mod drive_grid;
#[path = "bfq790_rf/periodic_diagnostics.rs"]
mod periodic_diagnostics;
#[path = "bfq790_rf/periodic_point.rs"]
mod periodic_point;
#[path = "bfq790_rf/policy.rs"]
mod policy;
#[cfg(test)]
#[path = "bfq790_rf/policy_tests.rs"]
mod policy_tests;
#[path = "bfq790_rf/profile.rs"]
mod profile;
#[path = "bfq790_rf/projection.rs"]
mod projection;
#[path = "bfq790_rf/seed.rs"]
mod seed;
use policy::{KrylovBudget, RefinementPolicy};
#[path = "bfq790_rf/role_json.rs"]
mod role_json;
const PEAKS: [f64; 19] = [
    0.001, 0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5, 0.75, 1., 1.5, 2.,
    3., 4., 5.,
];
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Stage {
    HbScreen,
    PublicSmoke,
    PublicFamily,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Spec {
    schema: String,
    stage: Stage,
    recipe: Bfq790AmplifierRecipe,
    qualified_dc_voltage_state: Vec<f64>,
    qualified_dc_voltage_binding: Value,
    drive_peaks_v: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    drive_grid_policy: Option<drive_grid::DriveGridPolicy>,
    provenance: Value,
    #[serde(default, skip_serializing_if = "RefinementPolicy::is_legacy")]
    refinement_policy: RefinementPolicy,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    finite_spectral_reference: Option<metaclaw_circuit::periodic_spectral::FiniteSpectralControls>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    periodic_grid_policy: Option<drive_grid::PeriodicGridPolicy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    initial_fourier_guess: Option<Box<job::PhysicalFourierGuess>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    krylov_budget: Option<KrylovBudget>,
}
fn invalid(s: &str) -> Error {
    Error::InvalidInput(s.into())
}
fn options() -> hb::AcceleratedOptions {
    hb::AcceleratedOptions {
        newton: NewtonOptions {
            absolute_tolerance: 1e-11,
            relative_tolerance: 0.,
            max_iterations: 100,
            max_backtracks: 20,
            difference_step: 1e-6,
        },
        limits: hb::AcceleratedLimits {
            maximum_order_per_axis: 255,
            ..Default::default()
        },
        ..Default::default()
    }
}
fn options_for(policy: RefinementPolicy) -> hb::AcceleratedOptions {
    let mut options = options();
    if policy.orders()[1] > 255 {
        options.limits.maximum_order_per_axis = 1023;
        options.limits.maximum_modes = 2047;
        options.limits.maximum_unknowns = 131072;
        options.limits.maximum_workspace_bytes = 1024 * 1024 * 1024;
    }
    options
}
fn options_for_spec(spec: &Spec, dimension: usize) -> Result<hb::AcceleratedOptions> {
    let mut options = options_for(spec.refinement_policy);
    if let Some(budget) = spec.krylov_budget {
        if budget.restart < options.krylov.restart
            || budget.maximum_iterations < options.krylov.maximum_iterations
        {
            return Err(invalid("Krylov budget may only increase work capacity"));
        }
        options.krylov.restart = budget.restart;
        options.krylov.maximum_iterations = budget.maximum_iterations;
        options.krylov.validate()?;
        let highest = spec
            .refinement_policy
            .ladder()
            .and_then(|v| v.last().and_then(|x| x.first()).copied())
            .unwrap_or(spec.refinement_policy.orders()[1]);
        let unknowns = highest
            .checked_mul(2)
            .and_then(|h| h.checked_add(1))
            .and_then(|h| h.checked_mul(dimension))
            .ok_or(Error::Budget)?;
        if metaclaw_circuit::krylov::workspace_bytes(unknowns, budget.restart)?
            > options.krylov.maximum_workspace_bytes
        {
            return Err(Error::Budget);
        }
    }
    Ok(options)
}
fn controls(base: &Bfq790Amplifier, family: bool) -> Result<ch::Controls> {
    let basis = base
        .symbolic_charge_directions()?
        .into_iter()
        .map(|v| {
            v.iter()
                .zip(&base.equation_scales)
                .map(|(x, s)| x / s)
                .collect()
        })
        .collect::<Vec<Vec<f64>>>();
    let time = periodic::TimeOptions {
        newton: NewtonOptions {
            absolute_tolerance: 1e-9,
            relative_tolerance: 0.,
            ..Default::default()
        },
        method: periodic::IntegrationMethod::ConstrainedTrBdf2,
        state_scales: vec![1.; base.network.dimension()],
        equation_scales: vec![1.; base.network.dimension()],
        charge_rank: Some(basis.len()),
        charge_row_basis: basis,
        ..Default::default()
    };
    Ok(ch::Controls {
        refinement_ladder: None,
        harmonic_balance: options(),
        aft_tolerance: 1e-6,
        harmonic_tolerance: 1e-6,
        orbit: ch::OrbitControls {
            finite_spectral_reference: None,
            period_s: 5e-7,
            base_steps: 512,
            time,
            closure_tolerance: 1e-7,
            full_state_refinement_tolerance: 1e-3,
            output_waveform_tolerance: 1e-3,
            stability_margin: 1e-5,
            shooting_newton: Some(NewtonOptions::default()),
        },
        maximum_points: 19,
        compression_drop_db: 1.,
        require_compression_crossing: false,
        ip3_low_drive_points: 3,
        ip3_slope_tolerance: 0.1,
        require_ip3: false,
        gain_convention: ch::GainConvention::Transducer,
        require_model_limits: true,
        saturation: Some(ch::SaturationControls {
            maximum_absolute_slope_db_per_db: 0.1,
            minimum_consecutive_intervals: 2,
            require_plateau: family,
        }),
    })
}
fn spectral_readback_controls(
    base: &Bfq790Amplifier,
    policy: RefinementPolicy,
) -> Result<ch::Controls> {
    let mut result = controls(base, false)?;
    result.harmonic_balance.limits = options_for(policy).limits;
    Ok(result)
}
fn dc_to_base(base: &Bfq790Amplifier, x: &[f64]) -> Result<Vec<f64>> {
    let (_, embedding) = base.network.with_added_nodes(1)?;
    if x.len() != 35
        || base.network.dimension() != 33
        || x.iter().any(|v| !v.is_finite())
        || x[base.network.node_count] != 0.
        || x[34] != 0.
    {
        return Err(invalid("full35 zero-RF qualified DC source shape"));
    }
    (0..33).map(|i| Ok(x[embedding.map_state(i)?])).collect()
}
fn prepare(spec: &Spec) -> Result<(job::Request, Value, Bfq790Amplifier)> {
    drive_grid::validate(spec)?;
    if spec.stage == Stage::PublicSmoke
        && spec.drive_peaks_v != vec![0.001]
        && !drive_grid::is_periodic_point(spec)
    {
        return Err(invalid("one1mV smoke"));
    }
    if spec.stage == Stage::HbScreen && spec.drive_peaks_v.len() != 1 {
        return Err(invalid("one HB screen per job"));
    }
    if spec.stage == Stage::PublicFamily {
        let mut eligible = false;
        for triple in PEAKS.windows(3) {
            let mut expected = vec![0.001, 0.04, 0.5];
            expected.extend_from_slice(triple);
            expected.sort_by(f64::total_cmp);
            expected.dedup();
            eligible |= expected == spec.drive_peaks_v;
        }
        if !eligible {
            return Err(invalid(
                "fixedanchors plus one consecutive frozen3-node plateau",
            ));
        }
    }
    if spec.stage != Stage::HbScreen && spec.initial_fourier_guess.is_some() {
        return Err(invalid(
            "public characterization already has Fourier sweep continuation; HbScreen initial guess cannot be ignored",
        ));
    }
    let base = spec.recipe.build()?;
    let voltage = base.voltage_form()?;
    if serde_json::to_value(&voltage).map_err(|_| Error::NonFinite)?
        != spec.qualified_dc_voltage_binding
    {
        return Err(invalid("unchanged selected DC recipe/binding"));
    }
    let initial = dc_to_base(&base, &spec.qualified_dc_voltage_state)?;
    if spec.stage == Stage::HbScreen && spec.finite_spectral_reference.is_some() {
        return Err(invalid(
            "periodic spectral policy only applies to actual public PSS jobs",
        ));
    }
    if let Some(controls) = &spec.finite_spectral_reference {
        controls.validate()?;
        if controls.reported_modes != (1..=19).map(|h| vec![h]).collect::<Vec<_>>() {
            return Err(invalid("all original1..19 observer modes required"));
        }
    }
    let solver_options = options_for_spec(spec, base.network.dimension())?;
    let limits = solver_options.limits.clone();
    let lattice = hb::Lattice::new_accelerated(
        vec![2e6],
        vec![spec.refinement_policy.orders()[0]],
        4,
        &limits,
    )?;
    let request = if spec.stage == Stage::HbScreen {
        let mut network = base.network.clone();
        network.elements.extend([
            metaclaw_circuit::network::Element::Resistor {
                positive: Some(base.source_port.positive),
                negative: base.source_port.negative,
                ohms: base.recipe.source_ohms,
            },
            metaclaw_circuit::network::Element::Resistor {
                positive: Some(base.load_port.positive),
                negative: base.load_port.negative,
                ohms: base.recipe.load_ohms,
            },
        ]);
        network.validate()?;
        let mut source = base
            .dc_source
            .iter()
            .enumerate()
            .filter(|(_, x)| **x != 0.)
            .map(|(equation, x)| job::Coefficient {
                equation,
                mode: vec![0],
                re: *x,
                im: 0.,
            })
            .collect::<Vec<_>>();
        source.push(job::Coefficient {
            equation: base.source_port.positive,
            mode: vec![1],
            re: spec.drive_peaks_v[0] / (2. * base.recipe.source_ohms),
            im: 0.,
        });
        job::Request {
            schema: "metaclaw.circuit-request/1".into(),
            require_operating_limits: false,
            network,
            state_scales: base.state_scales.clone(),
            equation_scales: base.equation_scales.clone(),
            em: None,
            analysis: job::Analysis::HbRefined {
                lattice,
                source,
                initial_physical_state: initial,
                initial_fourier_guess: spec.initial_fourier_guess.clone(),
                options: solver_options.clone(),
                aft_tolerance: 1e-6,
                harmonic_tolerance: 1e-6,
                refinement_ladder: spec.refinement_policy.ladder(),
                higher_orders: if spec.refinement_policy.ladder().is_some() {
                    None
                } else {
                    Some(vec![spec.refinement_policy.orders()[1]])
                },
                require_model_limits: true,
                observations: vec![job::HarmonicObservation {
                    port: base.load_port.clone(),
                    modes: (1..=19).map(|h| vec![h]).collect(),
                    relative_tolerance: 0.001,
                    absolute_tolerance_v: 1e-13,
                }],
            },
        }
    } else {
        let dbm = spec
            .drive_peaks_v
            .iter()
            .map(|v| 10. * (v * v / (8. * base.recipe.source_ohms) * 1000.).log10())
            .collect();
        let mut request = base.power_job(
            lattice,
            vec![ch::Tone {
                mode: vec![1],
                phase_rad: 0.,
            }],
            dbm,
            controls(&base, spec.stage == Stage::PublicFamily)?,
        )?;
        if let job::Analysis::PowerCharacterization { request: p } = &mut request.analysis {
            p.initial_state = initial;
            p.controls.harmonic_balance = solver_options;
            p.controls.refinement_ladder = spec.refinement_policy.ladder().map(Box::new);
            p.controls.orbit.finite_spectral_reference =
                spec.finite_spectral_reference.clone().map(Box::new);
            p.controls.orbit.base_steps = drive_grid::periodic_grids(spec)[0];
        }
        request
    };
    if let job::Analysis::HbRefined {
        lattice,
        source,
        initial_fourier_guess: Some(guess),
        options,
        ..
    } = &request.analysis
    {
        let mut dc = vec![0.; request.network.dimension()];
        for coefficient in source.iter().filter(|c| c.mode.iter().all(|m| *m == 0)) {
            dc[coefficient.equation] = coefficient.re;
        }
        guess.prepare(
            &request.network,
            job::FourierGuessTarget {
                network: &request.network,
                state_scales: &request.state_scales,
                equation_scales: &request.equation_scales,
                dc_source: &dc,
            },
            lattice,
            &options.limits,
        )?;
    }
    let mut binding = json!({"base_Norton":base,"voltage_form":voltage,"actual_base_dimension":33,"actual_voltage_dimension":35,"physical_equivalence":"Vrf=knownTheveninvoltage; I_Vrf=âˆ’(Vrfâˆ’RFin)/Rs; all33sharedcoordinates preserved byactualStateEmbedding","source_load_each_once":true,"periodic_time_options_scope":"already scaled publicmodel; unitstate/equationscales; physicalcharge_row_basis divided byphysicalequationscales","symbolic_charge_rank_is_hint_only":true,"qf_evaluated_during_preparation":false,"selected_DC_provenance":spec.provenance});
    if spec.drive_grid_policy.is_some() {
        binding["source_contract"] = drive_grid::contract(spec)?.ok_or(Error::Dimension)?;
    }
    Ok((request, binding, base))
}
fn execute(
    spec: &Spec,
    request: job::Request,
    base: Bfq790Amplifier,
    orbit_readbacks: Option<&mut Vec<Value>>,
) -> Result<Value> {
    if drive_grid::is_periodic_point(spec) {
        return Err(Error::Unsupported("use source-bound accepted-HB periodic action; DC-only public warm start is not an accepted-HB seed".into()));
    }
    if spec.stage == Stage::HbScreen {
        return Err(Error::Unsupported("use typed immutable worker HBjob and readback; numericalfamily requires separate ROOTGO".into()));
    }
    if spec.stage == Stage::PublicSmoke
        && (spec.recipe.compatibility_profile != Bfq790CompatibilityProfile::Ngspice44EffectiveV1
            || spec.recipe.thermal_profile != ThermalProfile::SelfHeatingCard2015
            || spec.recipe.vbb_v != 0.77)
    {
        return Err(invalid(
            "only separatelyROOTauthorized effectiveSH0.77/1mV smoke",
        ));
    }
    let job::Analysis::PowerCharacterization { request: public } = request.analysis else {
        return Err(invalid("actual public characterization request"));
    };
    let model = audit::Audited::new(base, *spec.drive_peaks_v.last().ok_or(Error::Dimension)?)?;
    if orbit_readbacks.is_some() {
        *model.profile.borrow_mut() = Some(profile::OperationProfile::default());
    }
    let report = if let Some(records) = orbit_readbacks {
        ch::execute_with_orbit_observer(&model, &public, &mut |record| {
            records.push(serde_json::to_value(record).map_err(|e| invalid(&e.to_string()))?);
            Ok(())
        })?
    } else {
        ch::execute(&model, &public)?
    };
    if !report.completed
        || report.cases.len() != 1
        || report.cases[0].points.len() != spec.drive_peaks_v.len()
    {
        return Err(invalid("actual onepublicpoint completion"));
    }
    let proof = report.cases[0]
        .points
        .iter()
        .zip(&spec.drive_peaks_v)
        .map(|(point, peak)| {
            projection::qualify(
                &model.circuit,
                &point.refined,
                *peak,
                spec.refinement_policy,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let snapshots = model.fresh.borrow();
    let grids = [512, 1024, 2048];
    if grids.iter().any(|n| {
        !snapshots
            .iter()
            .any(|v| v["context"]["steps"].as_u64() == Some(*n))
    }) {
        return Err(invalid(
            "actual threegrid freshC/G initialization observations absent",
        ));
    }
    let mut value = json!({"analysis":"bfq790_public_smoke","public_entry":"characterization::execute","actual_dimension":33,"physical_voltage_form_dimension":35,"numerical":report,"four_HB_extra_proof":proof,"observational_model":{"fresh_initialization_C_G":*snapshots,"math_hooks_forwarded":true,"fresh_rank_pencil_gate":"actualimplementedconstrainedinitialization validated C/subspace/fullendpointpencil; declaredsymbolicspan isnot reportedasmeasuredrank","PSS_derivative_diagnostics":"quadratic/discrete estimates only; not exactcontinuouswindingcertificate"},"plateau":if spec.stage==Stage::PublicSmoke{"NOTTESTED singlepoint"}else{"actual family requires plateau and empirical4HB/3PSS evidence"},"physical_qualified":false,"native_qualified":false});
    if let Some(profile) = model.profile.borrow().as_ref() {
        value["operation_profile"] =
            serde_json::to_value(profile).map_err(|e| invalid(&e.to_string()))?;
    }
    Ok(value)
}
fn verify_hb_input(spec: &Spec, actual: &Value) -> Result<Bfq790Amplifier> {
    if spec.stage != Stage::HbScreen {
        return Err(invalid("readback requires frozen onepointHBspec"));
    }
    let (expected, _, base) = prepare(spec)?;
    if serde_json::to_value(expected).map_err(|_| Error::NonFinite)? != *actual {
        return Err(invalid(
            "actualworker input differs from regenerated frozenHBrequest",
        ));
    }
    Ok(base)
}
fn rejection(error: &Error, origin: &str) -> Value {
    let mut scope = "campaign_stop";
    let mut kind = "source_or_unknown";
    if origin == "scientific_qualification" {
        match error {
            Error::AnalysisFailure { stage, .. } => {
                if stage == "65536 retained-polynomial stress/Lipschitz rating refusal"
                    || stage == "signedDCsupplies/fullRFmeanphysicalpowerbalance"
                {
                    scope = "profile_boundary";
                    kind = "domain_rating_or_power";
                } else if stage == "exactHBphysical winding Ohm law"
                    || stage == "significant output harmonic magnitude/phase refinement failed"
                {
                    scope = "profile_boundary";
                    kind = "numerical_refinement_or_equation_gate";
                }
            }
            Error::InvalidInput(s)
                if [
                    "positive actual RF powers",
                    "DC package current ratings",
                    "fixed1..19 coefficient observations",
                    "actual RF supply voltage binding",
                    "RF source-bias winding KCL",
                    "physical Thevenin/Norton input current KCL",
                    "RF output/load current KCL",
                ]
                .contains(&s.as_str()) =>
            {
                scope = "profile_boundary";
                kind = "physical_power_rating_or_equation_gate";
            }
            _ => {}
        }
    }
    let receipt = if let Error::AnalysisFailure { receipt, .. } = error {
        Some(receipt)
    } else {
        None
    };
    json!({"scope":scope,"kind":kind,"origin":origin,"error":error.to_string(),"receipt":receipt,"no_retry":true})
}
fn readback_files(spec_path: &Path, result_path: &Path, dir: &Path) -> Result<Value> {
    let spec: Spec = serde_json::from_value(role_json::read(spec_path, role_json::Role::Input)?)
        .map_err(|e| invalid(&e.to_string()))?;
    let input = result_path
        .parent()
        .ok_or_else(|| invalid("result parent"))?
        .join("input.json");
    let actual = role_json::read(&input, role_json::Role::Input)?;
    let base = verify_hb_input(&spec, &actual)?;
    let raw = role_json::read(result_path, role_json::Role::Result)?;
    if raw["schema"] != "metaclaw.circuit-result/1"
        || raw["status"] != "numerical_converged"
        || raw["result"]["analysis"] != "hb_refined"
    {
        return Err(invalid("actualtypedHBworker result schema/status"));
    }
    let refined: ch::refinement::RefinedSolution =
        serde_json::from_value(raw["result"]["numerical"].clone())
            .map_err(|e| invalid(&e.to_string()))?;
    let qualified = (|| -> Result<Value> {
        let spectral = ch::readback::check_spectral_refinement(
            &refined,
            &base.load_port,
            &base.state_scales,
            &spectral_readback_controls(&base, spec.refinement_policy)?,
        )?;
        let proof = projection::qualify(
            &base,
            &refined,
            spec.drive_peaks_v[0],
            spec.refinement_policy,
        )?;
        drive_grid::annotate_readback(
            &spec,
            json!({"schema":"metaclaw.bfq790-hb-screen-readback/2","status":"HB_SCREEN_GATES_PASS","profile":spec.recipe.compatibility_profile,"thermal_profile":spec.recipe.thermal_profile,"peak_V":spec.drive_peaks_v[0],"proof":proof,"significant_spectral_refinement":spectral,"input_binding":actual,"source_paths":{"spec":spec_path,"actualworkerinput":input,"result":result_path},"parser_limits":{"input_bytes":4<<20,"result_bytes":256<<20},"no_solver_executed":true,"PSS_qualified":false,"native_qualified":false,"physical_qualified":false}),
        )
    })();
    match qualified {
        Ok(v) => Ok(v),
        Err(e) => {
            let failure = drive_grid::annotate_readback(
                &spec,
                json!({"schema":"metaclaw.bfq790-hb-screen-readback/2","status":"rejected","classification":rejection(&e,"scientific_qualification"),"source_paths":{"spec":spec_path,"result":result_path},"physical_qualified":false}),
            )?;
            std::fs::write(
                dir.join("failure.json"),
                serde_json::to_vec_pretty(&failure).map_err(|_| Error::NonFinite)?,
            )
            .map_err(|e| invalid(&format!("readbackoutput I/O: {e}")))?;
            Err(e)
        }
    }
}
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() == 6 && args[0] == "stage-periodic" {
        periodic_point::stage(
            Path::new(&args[1]),
            Path::new(&args[2]),
            Path::new(&args[3]),
            Path::new(&args[4]),
            Path::new(&args[5]),
        )?;
        return Ok(());
    }
    if args.len() == 3 && args[0] == "validate-periodic" {
        periodic_point::execute(Path::new(&args[1]), Path::new(&args[2]))?;
        return Ok(());
    }
    if args.len() == 3 && args[0] == "validate-periodic-diagnostic" {
        periodic_point::execute_diagnostic(Path::new(&args[1]), Path::new(&args[2]))?;
        return Ok(());
    }
    if args.len() == 6 && (args[0] == "seed-spec" || args[0] == "seed-spec-compact") {
        let index = args[4].to_string_lossy().parse::<usize>()?;
        let spec = seed::spec_from_retained(
            Path::new(&args[1]),
            Path::new(&args[2]),
            Path::new(&args[3]),
            index,
        )?;
        let bytes = seed::encode(&spec, args[0] == "seed-spec-compact")?;
        let mut output = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(Path::new(&args[5]))?;
        std::io::Write::write_all(&mut output, &bytes)?;
        return Ok(());
    }
    if args.len() == 4 && args[0] == "readback" {
        let dir = Path::new(&args[3]);
        fs::create_dir(dir)?;
        match readback_files(Path::new(&args[1]), Path::new(&args[2]), dir) {
            Ok(value) => {
                fs::write(
                    dir.join("readback.json"),
                    serde_json::to_vec_pretty(&value)?,
                )?;
                return Ok(());
            }
            Err(error) => {
                if !dir.join("failure.json").exists() {
                    fs::write(
                        dir.join("failure.json"),
                        serde_json::to_vec_pretty(
                            &json!({"schema":"metaclaw.bfq790-hb-screen-readback/2","status":"rejected","classification":rejection(&error,"input_binding_or_artifact"),"physical_qualified":false}),
                        )?,
                    )?;
                }
                return Err(Box::new(error));
            }
        }
    }
    if args.len() != 3 {
        return Err(
            "usage: bfq790-rf prepare|execute|execute-orbits SPEC NEW_OUTPUT_DIRECTORY".into(),
        );
    }
    let mode = args[0].to_string_lossy();
    if mode != "prepare" && mode != "execute" && mode != "execute-orbits" {
        return Err("explicit prepare/execute/execute-orbits".into());
    }
    if fs::metadata(&args[1])?.len() > 4 * 1024 * 1024 {
        return Err("bounded RF spec".into());
    }
    let raw_spec = role_json::read(Path::new(&args[1]), role_json::Role::Input)?;
    let spec: Spec = serde_json::from_value(raw_spec.clone())?;
    let (request, binding, base) = prepare(&spec)?;
    let root = Path::new(&args[2]);
    fs::create_dir(root)?;
    fs::write(
        root.join("input.json"),
        serde_json::to_vec_pretty(&request)?,
    )?;
    fs::write(
        root.join("BINDING.json"),
        serde_json::to_vec_pretty(&binding)?,
    )?;
    fs::write(
        root.join("PREPARATION.json"),
        serde_json::to_vec_pretty(
            &json!({"source_only":true,"stage":spec.stage,"compatibility_profile":spec.recipe.compatibility_profile,"thermal_profile":spec.recipe.thermal_profile,"qf_evaluated":false,"numerical_analysis_executed":false,"physical_qualified":false}),
        )?,
    )?;
    if mode == "execute" || mode == "execute-orbits" {
        let source_binding = if mode == "execute-orbits" {
            Some(
                json!({"spec":&raw_spec,"request":&request,"voltage_form":binding["voltage_form"],"base_Norton":binding["base_Norton"]}),
            )
        } else {
            None
        };
        let mut records = Vec::new();
        let observer = if mode == "execute-orbits" {
            Some(&mut records)
        } else {
            None
        };
        match execute(&spec, request, base, observer) {
            Ok(value) => {
                if let Some(source_binding) = source_binding {
                    if records.len() != spec.drive_peaks_v.len() {
                        return Err("actual orbit record roster".into());
                    }
                    fs::write(
                        root.join("PSS_TRAJECTORIES.json"),
                        serde_json::to_vec_pretty(&json!({
                            "schema":"metaclaw.bfq790-pss-trajectory-readback/1","source_binding":source_binding,
                            "readbacks":records,"public_report":&value,"physical_qualified":false,"native_qualified":false,
                            "coordinate_policy":"stored trajectories are normalized; physicalstate[i]=stored[i]*physical_state_scales[i]; equations normalized by physical_equation_scales[i]",
                            "source_phase_rad":0.
                        }))?,
                    )?;
                }
                fs::write(
                    root.join("result.json"),
                    serde_json::to_vec_pretty(
                        &json!({"schema":"metaclaw.bfq790-rf-result/1","status":"numerical_converged","result":value,"physical_qualified":false}),
                    )?,
                )?;
            }
            Err(e) => {
                let receipt = match &e {
                    Error::AnalysisFailure { receipt, .. } => Some(receipt.clone()),
                    _ => None,
                };
                fs::write(
                    root.join("failure.json"),
                    serde_json::to_vec_pretty(
                        &json!({"status":"failed","error":e.to_string(),"partial":receipt,"physical_qualified":false,"no_retry":true}),
                    )?,
                )?;
                return Err(Box::new(e));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn recipe(
        compatibility_profile: Bfq790CompatibilityProfile,
        thermal_profile: ThermalProfile,
    ) -> Bfq790AmplifierRecipe {
        Bfq790AmplifierRecipe {
            compatibility_profile,
            thermal_profile,
            numerical_region: ProspectiveNumericalRegion {
                name: "manufactured-unit-reference".into(),
                provenance: "manufactured unsolved source fixture; not qualified operatingpoint"
                    .into(),
                external_vbe_v: [-1.9, 1.2],
                external_vce_v: [-0.2, 5.],
                junction_temperature_k: [273.15, 423.15],
                signed_total_collector_current_a: [-0.3, 0.6],
                maximum_frequency_hz: 6e9,
            },
            ambient_temperature_k: 298.15,
            vcc_v: 2.,
            vbb_v: 0.77,
            emitter: EmitterConnection::Grounded,
            base_bias_choke: BiasChoke {
                henries: 47e-6,
                winding_ohms: 0.5,
            },
            collector_bias_choke: BiasChoke {
                henries: 47e-6,
                winding_ohms: 0.5,
            },
            input_coupling_farads: 10e-9,
            output_coupling_farads: 10e-9,
            source_ohms: 50.,
            load_ohms: 50.,
            scales: AmplifierScales {
                voltage_state_v: 1.,
                branch_current_a: 0.05,
                excess_phase_current_equivalent_a: 0.05,
                temperature_rise_k: 25.,
                electrical_equation_a: 0.05,
                voltage_equation_v: 1.,
                thermal_equation: if thermal_profile == ThermalProfile::Isothermal {
                    ThermalEquationScale::IsothermalConstraint { kelvin: 1. }
                } else {
                    ThermalEquationScale::SelfHeatingPower { watts: 0.1 }
                },
            },
        }
    }
    pub(super) fn spec(c: Bfq790CompatibilityProfile, t: ThermalProfile) -> Spec {
        let recipe = recipe(c, t);
        let voltage = recipe.build().unwrap().voltage_form().unwrap();
        Spec {
            schema: "metaclaw.bfq790-rf-spec/1".into(),
            stage: Stage::PublicSmoke,
            recipe,
            qualified_dc_voltage_state: voltage.initial_state.clone(),
            qualified_dc_voltage_binding: serde_json::to_value(voltage).unwrap(),
            drive_peaks_v: vec![0.001],
            drive_grid_policy: None,
            provenance: json!({"manufactured_unsolved":true}),
            refinement_policy: RefinementPolicy::default(),
            finite_spectral_reference: None,
            initial_fourier_guess: None,
            krylov_budget: None,
            periodic_grid_policy: None,
        }
    }
    #[test]
    fn four_profiles_source_shapes_and_exact33to35_mapping() {
        for c in [
            Bfq790CompatibilityProfile::LiteralCommittee12,
            Bfq790CompatibilityProfile::Ngspice44EffectiveV1,
        ] {
            for t in [
                ThermalProfile::Isothermal,
                ThermalProfile::SelfHeatingCard2015,
            ] {
                let s = spec(c, t);
                let (q, b, base) = prepare(&s).unwrap();
                assert_eq!(q.network.dimension(), 33);
                assert_eq!(b["actual_voltage_dimension"], 35);
                let job::Analysis::PowerCharacterization { request: p } = q.analysis else {
                    panic!()
                };
                assert_eq!(p.initial_state, base.initial_state);
                assert_eq!(p.controls.orbit.time.state_scales, vec![1.; 33]);
                assert_eq!(p.controls.orbit.time.equation_scales, vec![1.; 33]);
                assert_eq!(
                    p.controls.orbit.time.charge_rank,
                    Some(base.symbolic_charge_directions().unwrap().len())
                );
                assert!(!p.controls.saturation.unwrap().require_plateau);
                assert_eq!(p.terminations[0].source.branches.len(), 1);
                assert_eq!(p.terminations[0].load.branches.len(), 1);
                assert_eq!(
                    base.network
                        .elements
                        .iter()
                        .filter(|e| matches!(
                            e,
                            metaclaw_circuit::network::Element::Resistor { .. }
                        ))
                        .count(),
                    3
                );
            }
        }
    }
    #[test]
    fn all_math_and_admission_hooks_forward_exactly() {
        for c in [
            Bfq790CompatibilityProfile::LiteralCommittee12,
            Bfq790CompatibilityProfile::Ngspice44EffectiveV1,
        ] {
            for t in [
                ThermalProfile::Isothermal,
                ThermalProfile::SelfHeatingCard2015,
            ] {
                let (_, _, base) = prepare(&spec(c, t)).unwrap();
                let audited = audit::Audited::new(base.clone(), 0.001).unwrap();
                let x = base.initial_state.clone();
                let mut y = x.clone();
                y[20] += 1e-5;
                let mut a = vec![0.; 33];
                let mut b = vec![0.; 33];
                base.network.charge(&x, &mut a).unwrap();
                audited.charge(&x, &mut b).unwrap();
                assert_eq!(a, b);
                base.network.current(&x, &mut a).unwrap();
                audited.current(&x, &mut b).unwrap();
                assert_eq!(a, b);
                base.network.charge_increment(&x, &y, &mut a).unwrap();
                audited.charge_increment(&x, &y, &mut b).unwrap();
                assert_eq!(a, b);
                let aa = base
                    .network
                    .nonlinear_charge_remainder(&x, &y, &mut a)
                    .unwrap();
                let bb = audited.nonlinear_charge_remainder(&x, &y, &mut b).unwrap();
                assert_eq!((aa, a), (bb, b));
                assert_eq!(
                    format!("{:?}", base.network.analytic_jacobian(&x).unwrap()),
                    format!("{:?}", audited.analytic_jacobian(&x).unwrap())
                );
                for fs in [vec![0., 318e6], vec![6.01e9]] {
                    assert_eq!(
                        format!("{:?}", base.network.admit_frequencies(&fs)),
                        format!("{:?}", audited.admit_frequencies(&fs))
                    );
                }
                assert_eq!(
                    format!("{:?}", base.network.admit_time_domain()),
                    format!("{:?}", audited.admit_time_domain())
                );
                assert_eq!(
                    format!("{:?}", base.network.admit_envelope()),
                    format!("{:?}", audited.admit_envelope())
                );
                assert_eq!(
                    format!("{:?}", base.network.admit_envelope_band(&[2e6], &[1e3])),
                    format!("{:?}", audited.admit_envelope_band(&[2e6], &[1e3]))
                );
                for steps in [512, 2048, 65536] {
                    let context = metaclaw_circuit::PeriodicReferenceContext {
                        start_time_s: 0.,
                        period_s: 5e-7,
                        steps,
                        method: periodic::IntegrationMethod::ConstrainedTrBdf2,
                        purpose: metaclaw_circuit::PeriodicPurpose::DrivenShooting,
                        physical_spectral: None,
                    };
                    assert_eq!(
                        format!("{:?}", base.network.admit_periodic_reference(&context)),
                        format!("{:?}", audited.admit_periodic_reference(&context))
                    );
                }
            }
        }
    }
    #[test]
    fn package_ratings_are_observational_and_can_refuse() {
        let (_, _, base) = prepare(&spec(
            Bfq790CompatibilityProfile::Ngspice44EffectiveV1,
            ThermalProfile::SelfHeatingCard2015,
        ))
        .unwrap();
        let audited = audit::Audited::new(base.clone(), 0.001).unwrap();
        let mut x = base.initial_state.clone();
        x[0] = 7.;
        let dx = vec![0.; 33];
        let a = base.network.operating_limits(&x, &dx).unwrap();
        let b = audited.operating_limits(&x, &dx).unwrap();
        assert_eq!(
            serde_json::to_value(&a).unwrap(),
            serde_json::to_value(&b[..a.len()]).unwrap()
        );
        assert!(!b.last().unwrap().within_model_domain);
        let mut f = vec![0.; 33];
        let mut g = vec![0.; 33];
        base.network.current(&x, &mut f).unwrap();
        audited.current(&x, &mut g).unwrap();
        assert_eq!(f, g);
    }
    #[test]
    fn bad_source_binding_and_unapproved_ladder_refuse() {
        let mut s = spec(
            Bfq790CompatibilityProfile::Ngspice44EffectiveV1,
            ThermalProfile::SelfHeatingCard2015,
        );
        s.qualified_dc_voltage_binding["source_ohms"] = json!(51.);
        assert!(prepare(&s).is_err());
        s = spec(
            Bfq790CompatibilityProfile::Ngspice44EffectiveV1,
            ThermalProfile::SelfHeatingCard2015,
        );
        s.drive_peaks_v = vec![0.0011];
        assert!(prepare(&s).is_err());
    }
    #[test]
    fn hb_source_is_peak_over2_and_no_duplicated_termination() {
        let mut s = spec(
            Bfq790CompatibilityProfile::Ngspice44EffectiveV1,
            ThermalProfile::SelfHeatingCard2015,
        );
        s.stage = Stage::HbScreen;
        let (q, _, base) = prepare(&s).unwrap();
        assert_eq!(q.network.dimension(), 33);
        assert_eq!(
            q.network
                .elements
                .iter()
                .filter(|e| matches!(e, metaclaw_circuit::network::Element::Resistor { .. }))
                .count(),
            5
        );
        let job::Analysis::HbRefined {
            source,
            lattice,
            higher_orders,
            ..
        } = q.analysis
        else {
            panic!()
        };
        assert_eq!(lattice.orders, vec![79]);
        assert_eq!(lattice.oversample, 4);
        assert_eq!(higher_orders, Some(vec![159]));
        let c = source.iter().find(|c| c.mode == vec![1]).unwrap();
        assert_eq!(c.equation, base.source_port.positive);
        assert_eq!(c.re, 0.001 / 100.);
    }
    #[test]
    fn outerterminal_current_and_charge_are_constant_linear_stamp_projections() {
        for c in [
            Bfq790CompatibilityProfile::LiteralCommittee12,
            Bfq790CompatibilityProfile::Ngspice44EffectiveV1,
        ] {
            for thermal in [
                ThermalProfile::Isothermal,
                ThermalProfile::SelfHeatingCard2015,
            ] {
                let (_, _, base) = prepare(&spec(c, thermal)).unwrap();
                let metaclaw_circuit::network::Element::StandardVbic {
                    terminals,
                    parameters,
                    ambient_temperature_k,
                } = &base.network.elements[base.package.device_element]
                else {
                    panic!()
                };
                let range = base
                    .network
                    .internal_state_range(base.package.device_element)
                    .unwrap();
                let mut x = terminals
                    .iter()
                    .map(|i| i.map_or(0., |i| base.initial_state[i]))
                    .chain(base.initial_state[range].iter().copied())
                    .collect::<Vec<_>>();
                let first = parameters.evaluate(&x, *ambient_temperature_k).unwrap();
                for sample in 0..3 {
                    x[0] += 0.001;
                    x[1] += 0.0001;
                    x[4] -= 0.0003;
                    x[13] = sample as f64 * 5.;
                    let e = parameters.evaluate(&x, *ambient_temperature_k).unwrap();
                    assert_eq!(e.current_jacobian[..4], first.current_jacobian[..4]);
                    assert_eq!(e.charge_jacobian[..4], first.charge_jacobian[..4]);
                    for row in 0..4 {
                        let f = e.current_jacobian[row]
                            .iter()
                            .zip(&x)
                            .map(|(g, x)| g * x)
                            .sum::<f64>();
                        let q = e.charge_jacobian[row]
                            .iter()
                            .zip(&x)
                            .map(|(c, x)| c * x)
                            .sum::<f64>();
                        assert!((f - e.current[row]).abs() <= 1e-14 + 1e-13 * f.abs());
                        assert!((q - e.charge[row]).abs() <= 1e-27 + 1e-13 * q.abs());
                    }
                }
            }
        }
    }
    #[test]
    fn hb_readback_binding_is_exact_and_refusals_are_not_exitcode_guesses() {
        let mut s = spec(
            Bfq790CompatibilityProfile::Ngspice44EffectiveV1,
            ThermalProfile::SelfHeatingCard2015,
        );
        s.stage = Stage::HbScreen;
        let (q, _, _) = prepare(&s).unwrap();
        let actual = serde_json::to_value(q).unwrap();
        assert_eq!(
            verify_hb_input(&s, &actual).unwrap().network.dimension(),
            33
        );
        let mut wrong = actual.clone();
        wrong["analysis"]["source"][0]["re"] = json!(999.);
        assert!(verify_hb_input(&s, &wrong).is_err());
        let mut other = s.clone();
        other.drive_peaks_v = vec![0.002];
        assert!(verify_hb_input(&other, &actual).is_err());
        assert_eq!(
            rejection(&Error::Budget, "scientific_qualification")["scope"],
            "campaign_stop"
        );
        assert_eq!(
            rejection(
                &Error::InvalidInput("unknown".into()),
                "scientific_qualification"
            )["scope"],
            "campaign_stop"
        );
        assert_eq!(
            rejection(
                &Error::AnalysisFailure {
                    stage: "65536 retained-polynomial stress/Lipschitz rating refusal".into(),
                    receipt: json!({"observed":7.,"limit":6.1})
                },
                "scientific_qualification"
            )["scope"],
            "profile_boundary"
        );
        assert_eq!(
            rejection(
                &Error::InvalidInput("DC package current ratings".into()),
                "input_binding_or_artifact"
            )["scope"],
            "campaign_stop"
        );
    }
}
