//! Isolated finite-copper reference. Full fixture grids require a separate GO.
#[path = "pcb_line_reference/mod.rs"]
mod reference;
use reference::{
    Result,
    grid::{Grid2, Grid3},
    input::{Budget, Fixture},
    operator::Limits,
};
use serde_json::{Value, json};
use std::{fs, io::Write};
fn lower_wall(default: f64, argument: Option<&String>) -> Result<f64> {
    let Some(argument) = argument else {
        return Ok(default);
    };
    let seconds = argument
        .parse::<f64>()
        .map_err(|_| "wall cap must be numeric seconds")?;
    reference::require(
        seconds.is_finite() && seconds > 0. && seconds <= default,
        "wall argument can only lower the frozen case ceiling",
    )?;
    Ok(seconds)
}

struct Resources {
    wall: f64,
    artifact_bytes: usize,
    profile: &'static str,
    precision_middle: Option<reference::diagnostics::MiddleHiLoResources>,
}
fn resources(name: &str, args: &[String]) -> Result<Resources> {
    let ceiling = if name.starts_with("control") {
        60.
    } else if name.starts_with("dc") {
        120.
    } else if name.starts_with("mqs") {
        180.
    } else {
        90.
    };
    if args.len() == 3 || args.len() == 4 {
        return Ok(Resources {
            wall: lower_wall(ceiling, args.get(3))?,
            artifact_bytes: 64 << 20,
            profile: "default-lower-only/1",
            precision_middle: None,
        });
    }
    reference::require(
        args.len() == 6
            && args[5] == "pcb-middle-diagnostic/1"
            && matches!(name, "control1" | "dc1"),
        "explicit middle-only resource profile required",
    )?;
    reference::require(
        !args[4].is_empty() && args[4].bytes().all(|b| b.is_ascii_digit()),
        "artifact budget must be integer bytes",
    )?;
    let bytes = args[4]
        .parse::<usize>()
        .map_err(|_| "artifact byte overflow")?;
    let bytes = reference::diagnostics::admit_artifact_bytes(bytes)?;
    Ok(Resources {
        wall: lower_wall(if name == "control1" { 30. } else { 300. }, args.get(3))?,
        artifact_bytes: bytes,
        profile: "pcb-middle-diagnostic/1",
        precision_middle: None,
    })
}
fn resources_with_precision(name: &str, args: &[String], precision: bool) -> Result<Resources> {
    use reference::diagnostics::MiddleHiLoResources;
    if args.last().map(String::as_str) != Some(MiddleHiLoResources::PROFILE) {
        return resources(name, args);
    }
    reference::require(
        args.len() == 6 && args[0] == name,
        "exact closed middle hi-lo argument roster required",
    )?;
    reference::require(
        !args[4].is_empty() && args[4].bytes().all(|b| b.is_ascii_digit()),
        "artifact budget must be integer bytes",
    )?;
    let bytes = args[4]
        .parse::<usize>()
        .map_err(|_| "artifact byte overflow")?;
    let wall = lower_wall(if name == "control1" { 30. } else { 300. }, args.get(3))?;
    let token = MiddleHiLoResources::admit(
        name,
        if precision {
            reference::dc_precision::PROFILE
        } else {
            ""
        },
        wall,
        bytes,
    )?;
    Ok(Resources {
        wall: token.wall_seconds(),
        artifact_bytes: token.artifact_bytes(),
        profile: MiddleHiLoResources::PROFILE,
        precision_middle: Some(token),
    })
}
fn preconditioner_args(args: &[String]) -> Result<(&[String], bool)> {
    let multigrid = args
        .last()
        .is_some_and(|s| s == reference::multigrid::PROFILE);
    let args = if multigrid {
        &args[..args.len() - 1]
    } else {
        args
    };
    reference::require(!args.is_empty(), "case arguments required")?;
    reference::require(
        !multigrid
            || matches!(
                args[0].as_str(),
                "control0" | "control1" | "control2" | "dc0" | "dc1" | "dc2"
            ),
        "multigrid profile is DC-only",
    )?;
    Ok((args, multigrid))
}
fn execute(args: &[String]) -> Result<Value> {
    if args.first().is_some_and(|s| s == "replay-failed-dc1") {
        reference::require(
            args.len() == 3,
            "replay-failed-dc1 ORIGINAL_RUN NEW_OUTPUT requires3arguments",
        )?;
        return reference::dc_failed_replay::replay(
            std::path::Path::new(&args[1]),
            std::path::Path::new(&args[2]),
        );
    }
    if args.first().is_some_and(|s| s == "replay-dc") {
        reference::require(
            args.len() == 3,
            "replay-dc ORIGINAL_RESULT NEW_OUTPUT requires3arguments",
        )?;
        return reference::dc_replay::replay(std::path::Path::new(&args[1]));
    }
    let precision = args
        .last()
        .is_some_and(|s| s == reference::dc_precision::PROFILE);
    let args = if precision {
        &args[..args.len() - 1]
    } else {
        args
    };
    let (args, multigrid) = preconditioner_args(args)?;
    reference::require(
        !precision
            || matches!(
                args[0].as_str(),
                "control0" | "control1" | "control2" | "dc0" | "dc1" | "dc2"
            ),
        "precision profile is realDC only",
    )?;
    reference::require(
        args.len() == 3 || args.len() == 4 || args.len() == 6,
        "usage: pcb-line-reference CASE SOURCE NEW_OUTPUT [LOWER_WALL] or control1|dc1 SOURCE NEW_OUTPUT WALL_SECONDS ARTIFACT_BYTES pcb-middle-diagnostic/1",
    )?;
    let precision_middle = if args.last().map(String::as_str)
        == Some(reference::diagnostics::MiddleHiLoResources::PROFILE)
    {
        Some(resources_with_precision(&args[0], args, precision)?)
    } else {
        None
    };
    let raw = fs::read(&args[1]).map_err(|e| e.to_string())?;
    reference::require(raw.len() <= 1 << 20, "source byte cap")?;
    let source: Value = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
    let fixture = Fixture::from_source(&source)?;
    let name = args[0].as_str();
    if name == "describe" {
        reference::require(args.len() == 3, "describe has no numerical wall argument")?;
        return Ok(
            json!({"schema":"metaclaw.pcb-independent-reference/2","source":source,"native_executed":false,"grid_executed":false,"physical_qualified":false,"reference_domain":"DC and quasi-static0/0.1/1/2GHz; not14GHztruth","full_grid_requires_separate_coordinator_GO":true}),
        );
    }
    let budget = Budget {
        cells: 1_000_000,
        bytes: 1536 << 20,
    };
    let resource = match precision_middle {
        Some(v) => v,
        None => resources(name, args)?,
    };
    let result = if name.starts_with("dc") || name.starts_with("control") {
        let control = name.starts_with("control");
        let suffix = if control { &name[7..] } else { &name[2..] };
        let level = suffix.parse::<usize>().map_err(|_| "unknown DC case")?;
        reference::require(level < 3, "unfrozen DC level")?;
        let diagnostic_path = std::path::Path::new(&args[2]).with_extension("diagnostics");
        let mut limits = match resource.precision_middle {
            Some(token) => Limits::new_precision_middle(&diagnostic_path, &source, token)?,
            None => Limits::new(resource.wall)?.diagnostics(
                &diagnostic_path,
                &source,
                resource.artifact_bytes,
            )?,
        };
        limits.dc_multigrid = multigrid;
        limits.dc_precision = precision;
        let mut controls = json!({"internal_wall_seconds":limits.seconds,"iteration_cap":limits.iterations,"artifact_budget_bytes":resource.artifact_bytes,"resource_profile":resource.profile});
        if let Some(token) = resource.precision_middle {
            controls["case"] = json!(token.case());
            controls["required_precision_profile"] = json!(reference::dc_precision::PROFILE);
        }
        limits.record("resource-controls", &controls)?;
        let grid = Grid3::build(
            fixture,
            level,
            Budget {
                cells: 700_000,
                ..budget
            },
        )?;
        reference::dc::solve(fixture, &grid, control, &limits)?
    } else {
        let mqs = name.starts_with("mqs");
        let suffix = if mqs {
            &name[3..]
        } else {
            name.strip_prefix("es")
                .ok_or("unknown fixed reference case")?
        };
        let (level, margin, dirichlet) = match suffix {
            "0" => (0, 8., true),
            "1" => (1, 8., true),
            "2" => (2, 8., true),
            "16d" => (2, 16., true),
            "16n" => (2, 16., false),
            _ => return Err("unknown exterior/grid case".into()),
        };
        let limits = Limits::new(resource.wall)?.diagnostics(
            &std::path::Path::new(&args[2]).with_extension("diagnostics"),
            &source,
            resource.artifact_bytes,
        )?;
        limits.record(
            "resource-controls",
            &json!({"internal_wall_seconds":limits.seconds,"iteration_cap":limits.iterations,"artifact_budget_bytes":resource.artifact_bytes,"resource_profile":resource.profile}),
        )?;
        let grid = Grid2::build(fixture, level, margin, budget)?;
        if mqs {
            let mut values = Vec::new();
            for frequency in [0., 1e8, 1e9, 2e9] {
                values.push(reference::mqs::solve(
                    fixture, &grid, frequency, dirichlet, &limits,
                )?);
            }
            json!(values)
        } else {
            use reference::cross_section::{Law, admittance};
            let mut values = Vec::new();
            for law in [
                Law::Static,
                Law::Air,
                Law::Leakage,
                Law::Complex(1e8),
                Law::Complex(1e9),
                Law::Complex(2e9),
            ] {
                values.push(admittance(fixture, &grid, law, dirichlet, &limits)?);
            }
            json!(values)
        }
    };
    Ok(
        json!({"schema":if precision{"metaclaw.pcb-independent-reference/3"}else{"metaclaw.pcb-independent-reference/2"},"case":name,"source":source,"result":result,"physical_qualified":false,"grid_refinement_qualified":false,"native_executed":false,"limits":"No14GHz/full-wave authority; no qualification without frozen fullmatrix/refinement/exterior gates"}),
    )
}
#[cfg(test)]
mod resource_tests {
    use super::*;
    #[test]
    fn middle_hi_lo_is_distinct_closed_explicit_dd3_and_lower_only() {
        use reference::diagnostics::MiddleHiLoResources as M;
        let args = |case: &str, wall: &str, bytes: &str| {
            vec![
                case.into(),
                "input".into(),
                "output".into(),
                wall.into(),
                bytes.into(),
                M::PROFILE.into(),
            ]
        };
        for (case, wall) in [("control1", "30"), ("dc1", "300")] {
            let selected = args(case, wall, "268435456");
            let admitted = resources_with_precision(case, &selected, true).unwrap();
            assert_eq!(admitted.artifact_bytes, 256 << 20);
            assert_eq!(admitted.profile, M::PROFILE);
            assert!(admitted.precision_middle.is_some());
            assert!(resources_with_precision(case, &selected, false).is_err());
            assert!(resources(case, &selected).is_err());
        }
        for case in ["control0", "control2", "dc0", "dc2", "mqs1", "es1"] {
            assert!(resources_with_precision(case, &args(case, "30", "268435456"), true).is_err());
        }
        for (wall, bytes) in [
            ("301", "268435456"),
            ("NaN", "268435456"),
            ("300", "268435457"),
            ("300", "8191"),
            ("300", "256MiB"),
            ("0", "268435456"),
        ] {
            assert!(resources_with_precision("dc1", &args("dc1", wall, bytes), true).is_err());
        }
        assert!(
            resources_with_precision("control1", &args("control1", "30.001", "268435456"), true)
                .is_err()
        );
        let lowered =
            resources_with_precision("dc1", &args("dc1", "17", "134217728"), true).unwrap();
        assert_eq!(lowered.wall, 17.);
        assert_eq!(lowered.artifact_bytes, 128 << 20);
        assert!(
            M::admit(
                "dc1",
                "pcb-dc-double-double-defect-refinement/2",
                1.,
                256 << 20
            )
            .is_err()
        );
        assert!(M::admit("dc1", "", 1., 256 << 20).is_err());
        let default =
            resources_with_precision("dc1", &["dc1".into(), "in".into(), "out".into()], true)
                .unwrap();
        assert_eq!(default.wall, 120.);
        assert_eq!(default.artifact_bytes, 64 << 20);
    }
    #[test]
    fn middle_hi_lo_missing_precision_or_wrong_case_refuses_before_source_access() {
        let missing = vec![
            "dc1".into(),
            "must-not-read-source".into(),
            "must-not-create-output".into(),
            "300".into(),
            "268435456".into(),
            reference::diagnostics::MiddleHiLoResources::PROFILE.into(),
        ];
        assert!(execute(&missing).unwrap_err().contains("explicitDD3"));
        let mut wrong = missing;
        wrong[0] = "dc2".into();
        wrong.push(reference::dc_precision::PROFILE.into());
        assert!(execute(&wrong).unwrap_err().contains("exactcontrol1/dc1"));
    }
    #[test]
    fn multigrid_is_explicit_dc_only_and_does_not_change_resource_defaults() {
        let legacy = vec!["dc1".into(), "input".into(), "output".into()];
        let (base, mg) = preconditioner_args(&legacy).unwrap();
        assert!(!mg);
        assert_eq!(resources("dc1", base).unwrap().wall, 120.);
        let mut chosen = legacy.clone();
        chosen.push(reference::multigrid::PROFILE.into());
        let (base, mg) = preconditioner_args(&chosen).unwrap();
        assert!(mg);
        assert_eq!(resources("dc1", base).unwrap().wall, 120.);
        assert_eq!(resources("dc1", base).unwrap().artifact_bytes, 64 << 20);
        let mut middle = vec![
            "dc1".into(),
            "input".into(),
            "output".into(),
            "300".into(),
            "134217728".into(),
            "pcb-middle-diagnostic/1".into(),
        ];
        middle.push(reference::multigrid::PROFILE.into());
        let (base, mg) = preconditioner_args(&middle).unwrap();
        assert!(mg);
        assert_eq!(resources("dc1", base).unwrap().wall, 300.);
        for name in ["mqs0", "es0", "describe", "dc3"] {
            let invalid = vec![
                name.into(),
                "in".into(),
                "out".into(),
                reference::multigrid::PROFILE.into(),
            ];
            assert!(preconditioner_args(&invalid).is_err());
        }
        let invalid = vec![
            "dc1".into(),
            "in".into(),
            "out".into(),
            "dc-geometric-spd-vcycle/2".into(),
        ];
        let (base, mg) = preconditioner_args(&invalid).unwrap();
        assert!(!mg);
        assert!(resources("dc1", base).is_err());
    }
    #[test]
    fn explicit_wall_can_only_lower_case_ceiling() {
        assert_eq!(lower_wall(120., None).unwrap(), 120.);
        assert_eq!(lower_wall(120., Some(&"113.749".into())).unwrap(), 113.749);
        assert_eq!(lower_wall(60., Some(&"60".into())).unwrap(), 60.);
        for bad in ["NaN", "inf", "-1", "0", "120.01", "true", "5s"] {
            assert!(lower_wall(120., Some(&bad.into())).is_err());
        }
    }
    #[test]
    fn middle_optin_does_not_expand_default_or_other_case_resources() {
        let args = |name: &str, wall: &str, bytes: &str, profile: &str| {
            vec![
                name.into(),
                "input".into(),
                "output".into(),
                wall.into(),
                bytes.into(),
                profile.into(),
            ]
        };
        let admitted = resources(
            "dc1",
            &args("dc1", "300", "134217728", "pcb-middle-diagnostic/1"),
        )
        .unwrap();
        assert_eq!(admitted.wall, 300.);
        assert_eq!(admitted.artifact_bytes, 128 << 20);
        assert!(
            resources(
                "control1",
                &args("control1", "31", "134217728", "pcb-middle-diagnostic/1")
            )
            .is_err()
        );
        assert!(
            resources(
                "dc0",
                &args("dc0", "300", "134217728", "pcb-middle-diagnostic/1")
            )
            .is_err()
        );
        for (wall, bytes, profile) in [
            ("301", "134217728", "pcb-middle-diagnostic/1"),
            ("NaN", "134217728", "pcb-middle-diagnostic/1"),
            ("300", "134217729", "pcb-middle-diagnostic/1"),
            ("300", "0", "pcb-middle-diagnostic/1"),
            ("300", "128MiB", "pcb-middle-diagnostic/1"),
            ("300", "134217728", "unknown"),
        ] {
            assert!(resources("dc1", &args("dc1", wall, bytes, profile)).is_err());
        }
        let default = resources("dc1", &["dc1".into(), "in".into(), "out".into()]).unwrap();
        assert_eq!(default.wall, 120.);
        assert_eq!(default.artifact_bytes, 64 << 20);
    }
}
fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let result = execute(&args).and_then(|value| {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&args[2])
            .map_err(|e| e.to_string())?;
        file.write_all(
            serde_json::to_string_pretty(&value)
                .map_err(|e| e.to_string())?
                .as_bytes(),
        )
        .map_err(|e| e.to_string())
    });
    if let Err(error) = result {
        if let Some(output) = args.get(2) {
            let directory = std::path::Path::new(output).with_extension("diagnostics");
            if directory.is_dir()
                && let Ok(mut file) = fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(directory.join("CASE_REFUSAL.json"))
            {
                let _ = file.write_all(
                    json!({"status":"refused","error":error,"physical_qualified":false})
                        .to_string()
                        .as_bytes(),
                );
            }
        }
        eprintln!("PCB reference refused: {error}");
        std::process::exit(1);
    }
}
