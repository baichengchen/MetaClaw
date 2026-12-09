from __future__ import annotations

import importlib.util
import os
try:
    from scripts.yaml_data import YamlError, dumps, loads, read_yaml, write_yaml
except ImportError:
    from yaml_data import YamlError, dumps, loads, read_yaml, write_yaml
from pathlib import Path
import subprocess
import sys

import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "verify_python_suites.py"
SPEC = importlib.util.spec_from_file_location("metaclaw_verify_python_suites", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
subject = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = subject
SPEC.loader.exec_module(subject)


def _write_yaml(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(value, sort_keys=True), encoding="utf-8")


def _repository(
    root: Path,
    *,
    component_paths: tuple[tuple[str, str], ...],
    scripts: dict[str, str] | None = None,
) -> Path:
    for _, relative_path in component_paths:
        if relative_path != ".":
            (root / relative_path).mkdir(parents=True, exist_ok=True)
    _write_yaml(
        root / "docs/capabilities/registry.yaml",
        {
            "components": [
                {"id": component_id, "path": path}
                for component_id, path in component_paths
            ]
        },
    )
    _write_yaml(root / "package.yaml", {"scripts": scripts or {}})
    return root


def test_private_registry_component_is_optional_in_an_archive(tmp_path: Path) -> None:
    local = "python/metaclaw_solvers/harp/metamaterial"
    root = _repository(tmp_path, component_paths=(("historical", local), ("public", "public")))
    (root / local).rmdir()
    components, _ = subject._load_components(root)
    assert {"id": "historical", "path": local} in components
    (root / local).write_text("invalid component type", encoding="utf-8")
    with pytest.raises(subject.CoverageAuditError, match="not a directory"):
        subject._load_components(root)
    (root / local).unlink()
    (root / "public").rmdir()
    with pytest.raises(subject.CoverageAuditError, match="declared path does not exist: public"):
        subject._load_components(root)


def test_archive_only_exclusions_are_optional_and_untracked(tmp_path: Path) -> None:
    root = _repository(tmp_path, component_paths=(("workspace", "."),))
    local = subject.ReviewedPathExclusion("test_archived.py", "retained snapshot", "research", archive_only=True)
    report = subject.build_coverage_report(root, lanes=(), reviewed_path_exclusions=(local,), reviewed_specialized_npm_gates=())
    assert not report["errors"]
    with pytest.raises(subject.CoverageAuditError, match="declared path does not exist"):
        subject.build_coverage_report(root, lanes=(), reviewed_path_exclusions=(
            subject.ReviewedPathExclusion(local.path, local.reason, local.owner),
        ), reviewed_specialized_npm_gates=())
    if (subject.REPOSITORY_ROOT / ".git").exists():
        paths = [entry.path for entry in subject.REVIEWED_PATH_EXCLUSIONS if entry.archive_only]
        tracked = subprocess.check_output(("git", "ls-files", "--", *paths), cwd=subject.REPOSITORY_ROOT)
        assert not tracked, "Archive-only exclusions must not hide tracked tests"


def test_import_free_report_assigns_lane_and_both_reviewed_exclusion_kinds(
    tmp_path: Path,
) -> None:
    root = _repository(
        tmp_path,
        component_paths=(
            ("workspace", "."),
            ("owned", "owned"),
            ("special", "special"),
            ("manual", "manual"),
        ),
        scripts={
            "verify:special": (
                "python -m pytest -q owned/tests/test_owned.py "
                "special/test_special.py"
            ),
        },
    )
    (root / "owned/tests").mkdir(parents=True)
    (root / "owned/tests/test_owned.py").write_text(
        "raise AssertionError('coverage audit imported a test module')\n",
        encoding="utf-8",
    )
    (root / "special/test_special.py").write_text("this is invalid python !!!\n", encoding="utf-8")
    (root / "manual/test_manual.py").write_text("manual entrypoint\n", encoding="utf-8")

    lanes = (
        subject.VerificationLane("unit", "fixture lane", ("owned/tests",)),
    )
    exclusions = (
        subject.ReviewedPathExclusion(
            "manual/test_manual.py",
            "fixture manual entrypoint",
            "manual fixture command",
        ),
    )

    first = subject.build_coverage_report(
        root,
        lanes=lanes,
        reviewed_path_exclusions=exclusions,
        reviewed_specialized_npm_gates=("verify:special",),
    )
    second = subject.build_coverage_report(
        root,
        lanes=lanes,
        reviewed_path_exclusions=exclusions,
        reviewed_specialized_npm_gates=("verify:special",),
    )

    assert first == second
    assert first["valid"], first["errors"]
    assert first["registry"]["component_count"] == 4
    assert first["discovery"]["pytest_file_count"] == 3
    assert first["summary"] == {
        "lane_count": 1,
        "lane_owned_file_count": 1,
        "reviewed_exclusion_count": 2,
        "uncovered_file_count": 0,
        "duplicate_lane_file_count": 0,
        "specialized_npm_gate_count": 1,
        "specialized_npm_unique_test_file_count": 2,
        "specialized_npm_lane_reexecution_count": 1,
        "specialized_npm_only_exclusion_count": 1,
    }
    assert [entry["owner_kind"] for entry in first["reviewed_exclusions"]] == [
        "reviewed_path_exclusion",
        "specialized_npm_gate",
    ]


def test_only_checkout_root_managed_hfss_dependencies_are_pruned(tmp_path: Path) -> None:
    root = _repository(
        tmp_path,
        component_paths=(("workspace", "."), ("component", "component")),
    )
    paths = (
        "hfss-runtime/4be84a5567469ed7/Lib/site-packages/vendor/test_dependency.py",
        "component/test_source.py",
        "component/hfss-runtime/test_nested_source.py",
        "hfss-runtime-source/test_similarly_named_source.py",
    )
    for relative in paths:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("raise AssertionError('discovery must not import tests')\n", encoding="utf-8")
    discovered = subject._discover_pytest_files(root)
    assert discovered["pytest_files"] == sorted(paths[1:])
    report = subject.build_coverage_report(
        root,
        lanes=(subject.VerificationLane("component", "fixture", ("component",)),),
        reviewed_path_exclusions=(),
        reviewed_specialized_npm_gates=(),
    )
    assert report["summary"]["lane_owned_file_count"] == 2
    assert report["summary"]["uncovered_file_count"] == 1
    assert not report["valid"]


def test_generated_dependency_build_and_frontend_trees_are_pruned_without_hiding_neighbors(
    tmp_path: Path,
) -> None:
    root = _repository(
        tmp_path,
        component_paths=(
            ("workspace", "."),
            ("component", "component"),
            ("rust", "rust"),
        ),
    )
    generated = (
        "component/Lib/site-packages/vendor/tests/test_dependency.py",
        "component/.next/server/test_generated.py",
        "rust/target/debug/test_generated.py",
    )
    source = (
        "component/site-packages-source/test_source.py",
        "component/next-source/test_source.py",
        "rust/target-source/test_source.py",
    )
    for relative in (*generated, *source):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("raise AssertionError('discovery must not import tests')\n", encoding="utf-8")

    discovered = subject._discover_pytest_files(root)

    assert discovered["pytest_files"] == sorted(source)


def test_retained_research_evidence_trees_are_pruned_but_research_fails_closed(
    tmp_path: Path,
) -> None:
    root = _repository(
        tmp_path,
        component_paths=(("workspace", "."), ("research", "research")),
    )
    retained = (
        "research/artifacts/campaign-20260912/service-v1/test_restart_service.py",
        "research/filter_platform/examples/2026-09-09/source/test_copy.py",
    )
    lane_test = "research/tests/test_p.py"
    uncovered = "research/other/test_still_uncovered.py"
    for relative in (*retained, lane_test, uncovered):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("raise AssertionError('discovery must not import tests')\n", encoding="utf-8")

    discovered = subject._discover_pytest_files(root)
    assert not any(path in discovered["pytest_files"] for path in retained)
    assert discovered["pytest_files"] == sorted((lane_test, uncovered))

    report = subject.build_coverage_report(
        root,
        lanes=(subject.VerificationLane("research", "fixture", ("research/tests",)),),
        reviewed_path_exclusions=(),
        reviewed_specialized_npm_gates=(),
    )
    assert report["summary"]["lane_owned_file_count"] == 1
    assert report["lanes"][0]["files"] == [lane_test]
    assert report["uncovered_paths"] == [uncovered]
    assert not report["valid"]


def test_exact_delivery_snapshots_do_not_hide_neighbors_or_production_sweep_tests(tmp_path: Path) -> None:
    root = _repository(tmp_path, component_paths=(("workspace", "."), ("research", "research"), ("python", "python")))
    exclusions = tuple(entry for entry in subject.REVIEWED_PATH_EXCLUSIONS
                       if entry.owner == "flexible-antenna retained delivery verification")
    assert len(exclusions) == 6
    neighbors = {str(Path(entry.path).parent.as_posix()) + "/test_new_unreviewed.py" for entry in exclusions}
    live = {
        "python/metaclaw_core/tests/test_flexible_antenna_sweep.py",
        "python/metaclaw_solvers/flexible_antenna/tests/test_frequency_sweep.py",
        "python/metaclaw_solvers/flexible_antenna/tests/test_frequency_worker.py",
        "python/simulation/test_flexible_antenna_sweep_service.py",
    }
    for relative in ({entry.path for entry in exclusions} | neighbors | live):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("raise AssertionError('coverage must remain import-free')\n", encoding="utf-8")
    report = subject.build_coverage_report(
        root, lanes=(subject.VerificationLane("runtime", "fixture", ("python",)),),
        reviewed_path_exclusions=exclusions, reviewed_specialized_npm_gates=(),
    )
    assert report["summary"]["reviewed_exclusion_count"] == 6
    assert set(report["uncovered_paths"]) == neighbors
    assert set(report["lanes"][0]["files"]) == live
    assert not report["valid"]  # Each new neighboring file still needs review.


def test_uncovered_and_duplicate_lane_ownership_fail_closed(tmp_path: Path) -> None:
    root = _repository(
        tmp_path,
        component_paths=(("workspace", "."), ("component", "component")),
    )
    (root / "component/tests").mkdir(parents=True)
    (root / "component/tests/test_duplicate.py").write_text("pass\n", encoding="utf-8")
    (root / "component/test_uncovered.py").write_text("pass\n", encoding="utf-8")

    report = subject.build_coverage_report(
        root,
        lanes=(
            subject.VerificationLane("one", "first", ("component/tests",)),
            subject.VerificationLane(
                "two", "second", ("component/tests/test_duplicate.py",)
            ),
        ),
        reviewed_path_exclusions=(),
        reviewed_specialized_npm_gates=(),
    )

    assert not report["valid"]
    assert report["uncovered_paths"] == ["component/test_uncovered.py"]
    assert report["duplicate_lane_owners"] == {
        "component/tests/test_duplicate.py": ["one", "two"]
    }
    assert any(error.startswith("uncovered pytest file:") for error in report["errors"])
    assert any(error.startswith("duplicate lane ownership:") for error in report["errors"])


def test_repository_demos_lane_owns_nested_current_and_future_demo_tests(
    tmp_path: Path,
) -> None:
    root = _repository(
        tmp_path,
        component_paths=(("workspace", "."), ("demos", "demos")),
    )
    current = root / "demos/example/solver/test_current.py"
    future = root / "demos/another_demo/geometry/tests/test_future.py"
    current.parent.mkdir(parents=True)
    future.parent.mkdir(parents=True)
    current.write_text("pass\n", encoding="utf-8")
    future.write_text("pass\n", encoding="utf-8")

    demos_lane = next(lane for lane in subject.LANES if lane.name == "demos")
    report = subject.build_coverage_report(
        root,
        lanes=(demos_lane,),
        reviewed_path_exclusions=(),
        reviewed_specialized_npm_gates=(),
    )

    assert demos_lane.pytest_args == ("demos",)
    assert report["valid"], report["errors"]
    assert report["lanes"][0]["files"] == [
        "demos/another_demo/geometry/tests/test_future.py",
        "demos/example/solver/test_current.py",
    ]


def test_repository_solvers_lane_covers_nested_packages_with_isolated_collection(
    tmp_path: Path,
) -> None:
    root = _repository(
        tmp_path,
        component_paths=(("workspace", "."), ("solvers", "python/metaclaw_solvers")),
    )
    paths = (
        "python/metaclaw_solvers/antenna/tests/test_solver.py",
        "python/metaclaw_solvers/future_solver/tests/test_contract.py",
    )
    for relative_path in paths:
        path = root / relative_path
        path.parent.mkdir(parents=True)
        path.write_text("raise AssertionError('must not import tests')\n", encoding="utf-8")

    lane = next(lane for lane in subject.LANES if lane.name == "solvers")
    gpu_lane = next(lane for lane in subject.LANES if lane.name == "solvers-gpu")
    # HARP-033: the archived Python HARP solver has no lane and no lane collects
    # it. The solver lane names the git-ignored local reference only to ignore it.
    assert not any(candidate.name == "harp" for candidate in subject.LANES)
    assert [argument for candidate in subject.LANES for argument in candidate.pytest_args
            if "metaclaw_solvers/harp" in argument] == ["--ignore=python/metaclaw_solvers/harp"]
    assert "--ignore=python/metaclaw_solvers/harp" in lane.pytest_args
    local_reference = root / "python/metaclaw_solvers/harp/tests/test_archived.py"
    local_reference.parent.mkdir(parents=True)
    local_reference.write_text(
        "raise AssertionError('lane collected the git-ignored Python HARP reference')\n",
        encoding="utf-8",
    )
    gpu_path = "python/metaclaw_solvers/pngf_gpu/tests/test_gpu.py"
    (root / gpu_path).parent.mkdir(parents=True)
    (root / gpu_path).write_text("raise AssertionError('CPU lane imported GPU collector')\n", encoding="utf-8")
    report = subject.build_coverage_report(
        root,
        lanes=(lane, gpu_lane),
        reviewed_path_exclusions=(),
        reviewed_specialized_npm_gates=(),
    )

    assert "--import-mode=importlib" in lane.pytest_args
    assert "--confcutdir=python/metaclaw_solvers" in lane.pytest_args
    assert report["valid"], report["errors"]
    assert report["lanes"][0]["files"] == list(paths)
    assert report["lanes"][1]["files"] == [gpu_path]

    # Exercise pytest's actual import boundary, not just the configured flags.
    (root / "pytest.ini").write_text("[pytest]\npythonpath = python\n", encoding="utf-8")
    (root / "conftest.py").write_text(
        "raise AssertionError('solver lane imported parent conftest')\n", encoding="utf-8"
    )
    package = root / "python/metaclaw_solvers"
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "antenna/__init__.py").write_text("VALUE = 7\n", encoding="utf-8")
    for relative_path in paths:
        (root / relative_path).write_text(
            "from metaclaw_solvers.antenna import VALUE\n"
            "def test_canonical_import():\n    assert VALUE == 7\n",
            encoding="utf-8",
        )
    completed = subprocess.run(
        (sys.executable, "-m", "pytest", "-q", *lane.pytest_args),
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        shell=False,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "2 passed" in completed.stdout


def test_wave_one_and_slow_cohorts_have_explicit_lane_owners() -> None:
    lane_arguments = {
        lane.name: set(lane.pytest_args)
        for lane in subject.LANES
    }

    assert "python/metaclaw_board/tests" in lane_arguments["extended"]
    assert "python/metaclaw_core/materials/tests" in lane_arguments["extended"]
    assert "python/metaclaw_hfss/tests" in lane_arguments["metaclaw-hfss"]
    assert "python/metaclaw_hfss/batch/tests" in lane_arguments["metaclaw-hfss"]
    assert "python/metaclaw_hfss/campaign/tests" in lane_arguments["metaclaw-hfss"]
    assert "python/metaclaw_hfss/geometry/tests" in lane_arguments["metaclaw-hfss"]
    assert "python/metaclaw_hfss/ingest/tests" in lane_arguments["metaclaw-hfss"]
    assert "python/metaclaw_hfss/filter_pair/tests" in lane_arguments["metaclaw-hfss"]
    assert "python/metaclaw_hfss/runtime/tests" in lane_arguments["metaclaw-hfss"]
    assert "python/metaclaw_hfss/unit_cell_campaign/tests" in lane_arguments["metaclaw-hfss"]
    assert "python/metaclaw_hfss/unit_cell_labels/tests" in lane_arguments["metaclaw-hfss"]
    assert "python/simulation" in lane_arguments["simulation"]
    assert "rust/tools/test_prepare_suite_bindings.py" in lane_arguments["rust-tools"]
    assert "rust/tools/test_harp_free_lens.py" in lane_arguments["rust-tools"]
    assert "rust/tools/tests/test_board_hybrid_run.py" in lane_arguments["rust-tools"]
    assert "rust/tools/tests/test_e2e_timing_benchmark.py" in lane_arguments["rust-tools"]
    assert "rust/tools/tests/test_layout_em_hfss_reference.py" in lane_arguments["rust-tools"]
    assert "scripts/altium_verify/tests" in lane_arguments["support"]
    assert "scripts/altium_verify/models3d/tests" in lane_arguments["support"]
    assert "research/tests" in lane_arguments["provenance"]
    assert "python/simulation" not in lane_arguments["core"]


def test_git_ignored_private_material_is_owned_by_no_lane_and_hides_no_tracked_test(
    tmp_path: Path,
) -> None:
    # No lane may include a path that a clean checkout does not contain.
    for lane in subject.LANES:
        includes, _ = subject._lane_paths(subject.REPOSITORY_ROOT, lane)
        for included in includes:
            assert not any(
                subject._path_matches(included, private)
                for private in subject.LOCAL_PRIVATE_REPOSITORY_PATHS
            ), (lane.name, included)
            assert not subject._is_local_private_file(included), (lane.name, included)
    provenance = next(lane for lane in subject.LANES if lane.name == "provenance")
    assert [argument for argument in provenance.pytest_args
            if argument.startswith("--ignore-glob=")] == [
        f"--ignore-glob={pattern}" for pattern in subject.LOCAL_PRIVATE_FILE_GLOBS
    ]

    # The skip is exact: neighbours stay discovered and must have an owner.
    root = _repository(tmp_path, component_paths=(("workspace", "."),))
    private = (
        "paperSubmission/isca2027-records/benchmark/tests/test_benchmark.py",
        "python/metaclaw_solvers/harp/tests/test_archived.py",
        "research/hfss-native-reconstruction/hf3d/test_private.py",
        "research/tests/test_hf3d_atlas.py",
    )
    neighbours = (
        "paperSubmission/isca2027-other/test_public.py",
        "python/metaclaw_solvers/harp_bridge/test_bridge.py",
        "research/tests/nested/test_hf3d_nested.py",
        "research/tests/test_inventory.py",
    )
    for relative_path in (*private, *neighbours):
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("raise AssertionError('must not import tests')\n", encoding="utf-8")
    report = subject.build_coverage_report(
        root,
        lanes=(subject.VerificationLane(
            "research", "fixture",
            ("research/tests", "--ignore-glob=research/tests/test_hf3d_*.py"),
        ),),
        reviewed_path_exclusions=(),
        reviewed_specialized_npm_gates=(),
    )
    assert report["lanes"][0]["files"] == [
        "research/tests/nested/test_hf3d_nested.py",
        "research/tests/test_inventory.py",
    ]
    assert report["uncovered_paths"] == [
        "paperSubmission/isca2027-other/test_public.py",
        "python/metaclaw_solvers/harp_bridge/test_bridge.py",
    ]
    with pytest.raises(subject.CoverageAuditError, match="unreviewed ignore glob"):
        subject.build_coverage_report(
            root,
            lanes=(subject.VerificationLane(
                "research", "fixture", ("research/tests", "--ignore-glob=research/tests/test_*.py"),
            ),),
            reviewed_path_exclusions=(),
            reviewed_specialized_npm_gates=(),
        )

    # In a git checkout, prove the private paths hold no tracked pytest file.
    # A release export has no index and nothing private to hide.
    if not (subject.REPOSITORY_ROOT / ".git").exists():
        return
    tracked = subprocess.run(
        ("git", "ls-files", "-z", "--", *subject.LOCAL_PRIVATE_REPOSITORY_PATHS,
         *(f":(glob){pattern}" for pattern in subject.LOCAL_PRIVATE_FILE_GLOBS)),
        cwd=subject.REPOSITORY_ROOT, capture_output=True, text=True, check=True,
        shell=False, timeout=60,
    ).stdout.split("\0")
    assert [path for path in tracked
            if path and subject._is_pytest_filename(Path(path).name)] == []


def test_stale_exclusion_and_unreviewed_raw_pytest_command_are_errors(
    tmp_path: Path,
) -> None:
    root = _repository(
        tmp_path,
        component_paths=(("workspace", "."), ("component", "component")),
        scripts={"verify:surprise": "python -m pytest -q component/test_owned.py"},
    )
    (root / "component/test_owned.py").write_text("pass\n", encoding="utf-8")

    report = subject.build_coverage_report(
        root,
        lanes=(subject.VerificationLane("unit", "fixture", ("component",)),),
        reviewed_path_exclusions=(
            subject.ReviewedPathExclusion(
                "component/test_owned.py", "stale fixture exclusion", "manual"
            ),
        ),
        reviewed_specialized_npm_gates=(),
    )

    assert not report["valid"]
    assert "reviewed exclusion is already lane-owned:component/test_owned.py" in report["errors"]
    assert "unreviewed raw-pytest npm command:verify:surprise" in report["errors"]


def test_pytest_named_symlink_is_reported_and_never_followed(tmp_path: Path) -> None:
    root = _repository(
        tmp_path,
        component_paths=(("workspace", "."), ("component", "component")),
    )
    target = root / "component/manual_entrypoint.py"
    target.write_text("pass\n", encoding="utf-8")
    linked_test = root / "component/test_link.py"
    try:
        linked_test.symlink_to(target)
    except OSError as exc:
        pytest.skip(f"file symlinks are unavailable in this environment: {exc}")

    report = subject.build_coverage_report(
        root,
        lanes=(subject.VerificationLane("unit", "fixture", ("component",)),),
        reviewed_path_exclusions=(),
        reviewed_specialized_npm_gates=(),
    )

    assert not report["valid"]
    assert report["discovery"]["pytest_file_count"] == 0
    assert report["discovery"]["linked_test_paths"] == ["component/test_link.py"]
    assert report["errors"] == ["linked pytest path:component/test_link.py"]


def test_release_acceptance_is_explicit_and_requires_a_successful_lane_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(subject, "REPOSITORY_ROOT", tmp_path)
    commands = []
    write_report = True

    def run(command, **kwargs):
        commands.append(command)
        assert kwargs["env"]["PYTHONPATH"].split(os.pathsep)[:2] == [
            str(tmp_path / "python"), str(tmp_path),
        ]
        if "--metaclaw-release-report" in command and write_report:
            report_path = Path(command[command.index("--metaclaw-release-report") + 1])
            report_path.write_text(dumps({
                "schema": "metaclaw.release-test-acceptance/1", "lane": "core",
                "release_exit_code": 0, "status": "accepted_with_known_failures",
            }), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subject.subprocess, "run", run)
    assert subject.main(["--lane", "core"]) == 0
    assert "scripts.pytest_release_acceptance" not in commands[-1]
    assert subject.main(["--lane", "core", "--release-acceptance"]) == 0
    assert "scripts.pytest_release_acceptance" in commands[-1]
    assert "--ignore=python/simulation/test_template_dom_xss.py" not in commands[-1]
    write_report = False
    assert subject.main(["--lane", "core", "--release-acceptance"]) == 1


def test_lane_environment_reaches_contained_grandchild_away_from_checkout(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    package = root / "python/contained_import_fixture"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("VALUE = 37\n", encoding="utf-8")
    (root / "repository_import_fixture.py").write_text("VALUE = 41\n", encoding="utf-8")
    dependencies = tmp_path / "dependencies"
    dependencies.mkdir()
    (dependencies / "provisioned_import_fixture.py").write_text("VALUE = 43\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(dependencies))
    environment = subject._verification_environment(root)
    probe = (
        "from contained_import_fixture import VALUE as a; "
        "from repository_import_fixture import VALUE as b; "
        "from provisioned_import_fixture import VALUE as c; "
        "assert (a,b,c)==(37,41,43); print('contained import passed')"
    )
    parent = (
        "import subprocess,sys; "
        f"result=subprocess.run([sys.executable,'-c',{probe!r}],check=False); "
        "raise SystemExit(result.returncode)"
    )
    result = subprocess.run(
        [sys.executable, "-c", parent], cwd=tmp_path, env=environment,
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "contained import passed" in result.stdout
    assert os.environ["PYTHONPATH"] == str(dependencies)


_CLI_SOURCE = "def main():\n    return 0\nif __name__ == '__main__':\n    raise SystemExit(main())\n"


def test_guarded_cli_is_parsed_without_import_and_legacy_classifications_are_unchanged(tmp_path):
    root = _repository(tmp_path, component_paths=(("workspace", "."), ("manual", "manual")))
    (root / "manual/test_cli.py").write_text(
        "raise RuntimeError('the audit must never import this CLI')\n" + _CLI_SOURCE,
        encoding="utf-8",
    )
    # Legacy evidence/manual classifications keep their existing behavior.
    (root / "manual/test_legacy.py").write_text("not valid Python !!!\n", encoding="utf-8")
    report = subject.build_coverage_report(
        root, lanes=(), reviewed_specialized_npm_gates=(),
        reviewed_path_exclusions=(
            subject.ReviewedPathExclusion("manual/test_cli.py", "separate CLI gate", "owner", "standalone_cli"),
            subject.ReviewedPathExclusion("manual/test_legacy.py", "legacy evidence", "owner"),
        ),
    )
    assert report["valid"], report["errors"]
    assert report["reviewed_exclusions"][0]["role"] == "standalone_cli"
    assert "role" not in report["reviewed_exclusions"][1]


@pytest.mark.parametrize("changed_source", [
    _CLI_SOURCE + "\ndef test_new_regression():\n    assert False\n",
    _CLI_SOURCE + "\nasync def test_async_regression():\n    assert False\n",
    _CLI_SOURCE + "\nclass TestNewRegression:\n    pass\n",
    _CLI_SOURCE + "\nfrom unittest import TestCase as Case\nclass Checks(Case):\n    def runTest(self):\n        self.fail()\n",
    _CLI_SOURCE + "\ndef pytest_collect_file(parent, file_path):\n    return None\n",
    _CLI_SOURCE + "\ndef load_tests(loader, tests, pattern):\n    return tests\n",
    _CLI_SOURCE + "\npytest_plugins = ['a_test_plugin']\n",
    _CLI_SOURCE + "\ntest_alias = lambda: None\n",
    _CLI_SOURCE.replace("def main():", "def other():"),
    "def main():\n    return 0\n",
    "def main(:\n    pass\n",
    "def main():\n    return 0\nif __name__ == '__main__':\n    (lambda: main())\n",
])
def test_guarded_cli_source_drift_fails_coverage(tmp_path, changed_source):
    root = _repository(tmp_path, component_paths=(("workspace", "."), ("manual", "manual")))
    (root / "manual/test_cli.py").write_text(changed_source, encoding="utf-8")
    report = subject.build_coverage_report(
        root, lanes=(), reviewed_specialized_npm_gates=(),
        reviewed_path_exclusions=(subject.ReviewedPathExclusion(
            "manual/test_cli.py", "separate CLI gate", "owner", "standalone_cli"),),
    )
    assert not report["valid"]
    assert any(error.startswith("invalid standalone CLI classification:manual/test_cli.py:")
               for error in report["errors"])
