from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from scientific_compiler import native_maxwell_protocol as protocol

from scientific_compiler import native_maxwell_reassembly as native


def _artifact(path: Path) -> dict[str, object]:
    return {
        "name": path.name,
        "sha256": native._sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def _case() -> dict[str, object]:
    return {
        "schema": native.CASE_SCHEMA,
        "operating_point_id": "guide-length-001",
        "role": "evaluator_plus_coarse",
        "assembly_role": "evaluator",
        "assembly_variant_id": "independent_evaluator_parameter_mapper/1.0",
        "family": "guide_length",
        "canonical_intent_epsilon": 1.0,
        "base_parameter": 0.1,
        "parameter_scale": 0.002,
        "width_m": 0.02,
        "height_m": 0.01,
        "length_m": 0.1,
        "mesh_resolution_m": 0.001,
        "mesh_cells_per_wavelength": 30,
        "frequencies_hz": [10.0e9, 11.0e9, 12.0e9],
    }


def _write_xml(path: Path, case: dict[str, object]) -> None:
    normalized = native._normalize_expected_case(case)
    frequencies = normalized["frequencies_hz"]
    root = ET.Element("openEMS")
    fdtd = ET.SubElement(root, "FDTD", NumberOfTimesteps="2000000", endCriteria="1e-06")
    ET.SubElement(
        fdtd,
        "Excitation",
        f0=str((frequencies[0] + frequencies[-1]) / 2.0),
        fc=str((frequencies[-1] - frequencies[0]) / 2.0),
    )
    ET.SubElement(
        fdtd,
        "BoundaryCond",
        xmin="PEC",
        xmax="PEC",
        ymin="PEC",
        ymax="PEC",
        zmin="PML_8",
        zmax="PML_8",
    )
    structure = ET.SubElement(root, "ContinuousStructure")
    grid = ET.SubElement(
        structure, "RectilinearGrid", DeltaUnit=str(native.CSXCAD_UNIT_M)
    )
    for tag, dimension in zip(
        ("XLines", "YLines", "ZLines"),
        (normalized["width_m"], normalized["height_m"], normalized["length_m"]),
    ):
        if tag == "ZLines":
            values = native._anchored_z_mesh_contract(normalized)["lines"]
        else:
            design_axis = {"XLines": "width", "YLines": "height"}[tag]
            values = native._mesh_lines(
                float(dimension),
                float(normalized["mesh_max_cell_m"]),
                design_length=float(normalized[f"mesh_design_{design_axis}_m"]),
            )
        values = np.asarray(values) / native.CSXCAD_UNIT_M
        element = ET.SubElement(grid, tag, Qty=str(len(values)))
        element.text = ",".join(format(float(item), ".17g") for item in values)
    properties = ET.SubElement(structure, "Properties")
    resolution = float(normalized["mesh_resolution_m"])
    excitation_z = 10.0 * resolution
    excitation = ET.SubElement(
        properties,
        "Excitation",
        Name="port_excite_0",
        Enabled="1",
        Type="0",
        Excite="1,1,0",
    )
    excitation_box = ET.SubElement(ET.SubElement(excitation, "Primitives"), "Box")
    ET.SubElement(
        excitation_box,
        "P1",
        X="0",
        Y="0",
        Z=format(excitation_z / native.CSXCAD_UNIT_M, ".17g"),
    )
    ET.SubElement(
        excitation_box,
        "P2",
        X=format(float(normalized["width_m"]) / native.CSXCAD_UNIT_M, ".17g"),
        Y=format(float(normalized["height_m"]) / native.CSXCAD_UNIT_M, ".17g"),
        Z=format(excitation_z / native.CSXCAD_UNIT_M, ".17g"),
    )
    for name, z in (
        ("port_ut_0", 15.0 * resolution),
        ("port_it_0", 15.0 * resolution),
        ("port_ut_1", float(normalized["length_m"]) - 15.0 * resolution),
        ("port_it_1", float(normalized["length_m"]) - 15.0 * resolution),
    ):
        probe = ET.SubElement(properties, "ProbeBox", Name=name)
        box = ET.SubElement(ET.SubElement(probe, "Primitives"), "Box")
        ET.SubElement(
            box, "P1", X="0", Y="0", Z=format(z / native.CSXCAD_UNIT_M, ".17g")
        )
        ET.SubElement(
            box,
            "P2",
            X=format(float(normalized["width_m"]) / native.CSXCAD_UNIT_M, ".17g"),
            Y=format(float(normalized["height_m"]) / native.CSXCAD_UNIT_M, ".17g"),
            Z=format(z / native.CSXCAD_UNIT_M, ".17g"),
        )
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _write_trace(
    path: Path, time: np.ndarray, values: np.ndarray, purity: float
) -> None:
    path.write_text(
        "\n".join(
            f"{t:.17g} {value:.17g} {purity:.17g}" for t, value in zip(time, values)
        )
        + "\n",
        encoding="utf-8",
    )


def _make_report(
    tmp_path: Path, *, case: dict[str, object] | None = None
) -> tuple[Path, dict[str, object], str, str, str]:
    root = tmp_path / "run"
    root.mkdir()
    case = _case() if case is None else case
    normalized = native._normalize_expected_case(case)
    model = root / "openems-model.xml"
    _write_xml(model, case)
    stdout = root / "openems-stdout.txt"
    stderr = root / "openems-stderr.txt"
    stdout.write_text("Energy: ~1.0e-7 (-65 dB)\n", encoding="utf-8")
    stderr.write_text("", encoding="utf-8")
    stats = root / "openEMS_stats.txt"
    stats.write_text("residual=-65 dB\n", encoding="utf-8")
    electric_field = root / "et"
    magnetic_field = root / "ht"
    electric_field.write_bytes(b"native-electric-field")
    magnetic_field.write_bytes(b"native-magnetic-field")

    count = 2048
    time = np.arange(count, dtype=float) * 1.0e-12
    frequencies = np.asarray(normalized["frequencies_hz"], dtype=float)
    carrier = sum(
        (index + 1.0) * np.cos(2.0 * math.pi * frequency * time + index * 0.17)
        for index, frequency in enumerate(frequencies)
    )
    _write_trace(root / "port_ut_0", time, carrier, 1.0)
    _write_trace(root / "port_it_0", time, 0.0017 * carrier, 0.99)
    _write_trace(root / "port_ut_1", time, 0.41 * carrier, 0.99)
    _write_trace(root / "port_it_1", time, -0.0009 * carrier, 0.99)
    replay = native.recompute_raw_sparameters(root, normalized)
    npz = root / "native-sparameters.npz"
    np.savez_compressed(
        npz,
        frequencies_hz=replay["frequencies_hz"],
        s11=replay["s11"],
        s21=replay["s21"],
    )

    executable = tmp_path / "openEMS.exe"
    executable.write_bytes(b"test-openems-executable")
    dll = tmp_path / "openEMS.dll"
    dll.write_bytes(b"test-openems-dll")
    worker_source = Path(native.__file__).resolve()
    assembly_source = Path(__file__).resolve()
    worker_hash = native._sha256_file(worker_source)
    assembly_hash = native._sha256_file(assembly_source)
    executable_hash = native._sha256_file(executable)
    package_receipts = []
    for name in ("openEMS", "CSXCAD", "numpy"):
        package_path = tmp_path / f"{name}.py"
        package_path.write_text(f"# retained {name} identity\n", encoding="utf-8")
        package_receipts.append(
            {
                "module": name,
                "path": str(package_path),
                "sha256": native._sha256_file(package_path),
                "version": "test",
                "package_pyd_hashes": [],
                "available": True,
            }
        )
    retained_worker = root / "retained-worker-source.py"
    retained_mapper = root / "retained-assembly-mapper-source.py"
    retained_worker.write_bytes(worker_source.read_bytes())
    retained_mapper.write_bytes(assembly_source.read_bytes())
    retained_protocol = root / "retained-data-protocol.py"
    retained_codec = root / "retained-yaml-io.py"
    retained_protocol.write_bytes(protocol.SOURCE_PATH.read_bytes())
    retained_codec.write_bytes(protocol.CODEC_PATH.read_bytes())
    normalized = {
        **normalized,
        "assembly_source_path": str(assembly_source),
        "assembly_source_sha256": assembly_hash,
    }
    mesh = native._verify_xml_semantics(model, normalized)
    process = {
        "pid": 4123,
        "started_ns": 100,
        "ended_ns": 200,
        "wall_seconds": 0.1,
        "argv": [str(executable), str(model), "--numThreads=1", "--dump-statistics"],
        "exit_code": 0,
        "timed_out": False,
    }

    def complex_value(value: np.ndarray) -> dict[str, list[float]]:
        return {"real": value.real.tolist(), "imag": value.imag.tolist()}

    scope = {
        "local_separate_path_only": True,
        "independent_evaluator_attestation": False,
        "publication_claim_authorized": False,
        "operator_claim_authorized": False,
        "b2_claim_authorized": False,
        "performance_claim_authorized": False,
    }
    report: dict[str, object] = {
        "schema": native.WORKER_SCHEMA,
        "execution_id": "0123456789abcdef0123456789abcdef",
        "operating_point_id": normalized["operating_point_id"],
        "role": normalized["role"],
        "assembly_role": normalized["assembly_role"],
        "canonical_intent_epsilon": normalized["canonical_intent_epsilon"],
        "physical_epsilon": normalized["physical_epsilon"],
        "physical_parameter": normalized["physical_parameter"],
        "family": normalized["family"],
        "frequencies_hz": frequencies.tolist(),
        "s11": complex_value(replay["s11"]),
        "s21": complex_value(replay["s21"]),
        "case": case,
        "case_sha256": native._sha256_yaml(case),
        "normalized_case": normalized,
        "normalized_case_sha256": native._sha256_yaml(normalized),
        "assembly_source_path": str(assembly_source),
        "assembly_source_sha256": assembly_hash,
        "generator": {
            "source_path": str(worker_source),
            "source_sha256": worker_hash,
            "interpreter": {
                "path": str(Path(sys.executable).resolve()),
                "sha256": native._sha256_file(Path(sys.executable).resolve()),
                "version": sys.version.split()[0],
            },
            "packages": package_receipts,
        },
        "source_artifacts": {
            "worker": _artifact(retained_worker),
            "assembly_mapper": _artifact(retained_mapper),
            "data_protocol": _artifact(retained_protocol),
            "yaml_codec": _artifact(retained_codec),
        },
        "runtime": {
            "executable_path": str(executable),
            "executable_sha256": executable_hash,
            "runtime_dll_manifest": [
                {
                    "name": dll.name,
                    "sha256": native._sha256_file(dll),
                    "size_bytes": dll.stat().st_size,
                }
            ],
        },
        "process": process,
        "process_receipt_sha256": native._sha256_yaml(process),
        "model_xml": _artifact(model),
        "project_model_semantics_sha256": native._sha256_yaml(
            {
                "case": normalized,
                "model_xml_sha256": native._sha256_file(model),
                "mesh": mesh,
            }
        ),
        "mesh": mesh,
        "stdout": _artifact(stdout),
        "stderr": _artifact(stderr),
        "raw_artifacts": [_artifact(root / name) for name in native.RAW_NAMES],
        "stats_artifacts": [_artifact(stats)],
        "native_solver_artifacts": [
            _artifact(electric_field),
            _artifact(magnetic_field),
        ],
        "npz": _artifact(npz),
        "raw_sparameters_independently_recomputed": True,
        "convergence": {
            "converged": True,
            "maximum_timesteps_reached": False,
            "minus_60db_or_endcriterion_observed": True,
            "minimum_native_energy_db": -65.0,
        },
        "converged": True,
        "native_execution_verified": True,
        "scope": scope,
        **scope,
    }
    report["report_sha256"] = native._sha256_yaml(report)
    report_path = root / "native-maxwell-report.yaml"
    report_path.write_bytes(native._canonical_bytes(report) + b"\n")
    return report_path, case, worker_hash, assembly_hash, executable_hash


def _verify(
    fixture: tuple[Path, dict[str, object], str, str, str]
) -> dict[str, object]:
    path, case, worker, assembly, executable = fixture
    return native.verify_native_maxwell_run(
        path,
        expected_case=case,
        trusted_worker_source_sha256=worker,
        trusted_assembly_source_sha256=assembly,
        trusted_openems_executable_sha256=executable,
        trusted_protocol_source_sha256=native._sha256_file(protocol.SOURCE_PATH),
        trusted_codec_source_sha256=native._sha256_file(protocol.CODEC_PATH),
    )


def test_independent_raw_replay_accepts_complete_native_receipt(tmp_path: Path) -> None:
    verified = _verify(_make_report(tmp_path))

    assert verified["valid"] is True
    assert verified["terminal"] == "verified_local_native_output_reassembly"
    assert verified["scope"]["operator_matrices_exported"] is False
    assert verified["scope"]["publication_authorized"] is False


def test_zeroed_raw_trace_with_rehashed_report_is_rejected(tmp_path: Path) -> None:
    fixture = _make_report(tmp_path)
    report_path = fixture[0]
    report = protocol.loads(report_path.read_text(encoding="utf-8"))
    raw = report_path.parent / "port_ut_0"
    rows = [line.split() for line in raw.read_text(encoding="utf-8").splitlines()]
    raw.write_text(
        "\n".join(f"{fields[0]} 0 {fields[2]}" for fields in rows) + "\n",
        encoding="utf-8",
    )
    report["raw_artifacts"][0] = _artifact(raw)
    report.pop("report_sha256")
    report["report_sha256"] = native._sha256_yaml(report)
    report_path.write_bytes(native._canonical_bytes(report) + b"\n")

    with pytest.raises(native.NativeReassemblyError, match="raw-to-S replay mismatch"):
        _verify(fixture)


def test_mutated_npz_with_rehashed_report_is_rejected(tmp_path: Path) -> None:
    fixture = _make_report(tmp_path)
    report_path = fixture[0]
    report = protocol.loads(report_path.read_text(encoding="utf-8"))
    npz = report_path.parent / "native-sparameters.npz"
    with np.load(npz, allow_pickle=False) as archive:
        frequency = archive["frequencies_hz"]
        s11 = archive["s11"].copy()
        s21 = archive["s21"].copy()
    s11[0] += 0.2
    np.savez_compressed(npz, frequencies_hz=frequency, s11=s11, s21=s21)
    report["npz"] = _artifact(npz)
    report.pop("report_sha256")
    report["report_sha256"] = native._sha256_yaml(report)
    report_path.write_bytes(native._canonical_bytes(report) + b"\n")

    with pytest.raises(native.NativeReassemblyError, match="npz s11"):
        _verify(fixture)


def test_mapper_source_substitution_is_rejected(tmp_path: Path) -> None:
    fixture = _make_report(tmp_path)
    wrong_hash = "0" * 64

    with pytest.raises(native.NativeReassemblyError, match="mapper authority"):
        native.verify_native_maxwell_run(
            fixture[0],
            expected_case=fixture[1],
            trusted_worker_source_sha256=fixture[2],
            trusted_assembly_source_sha256=wrong_hash,
            trusted_openems_executable_sha256=fixture[4],
            trusted_protocol_source_sha256=native._sha256_file(protocol.SOURCE_PATH),
            trusted_codec_source_sha256=native._sha256_file(protocol.CODEC_PATH),
        )


def test_run_set_rejects_duplicated_process_lineage(tmp_path: Path) -> None:
    verified = _verify(_make_report(tmp_path))
    copied = copy.deepcopy(verified)
    copied["execution_id"] = "fedcba9876543210fedcba9876543210"
    copied["report_sha256"] = "a" * 64
    copied["model_xml_sha256"] = "b" * 64

    with pytest.raises(native.NativeReassemblyError, match="process_receipt_sha256"):
        native.verify_native_maxwell_run_set([verified, copied])


def test_rehashed_xml_semantic_substitution_is_rejected(tmp_path: Path) -> None:
    fixture = _make_report(tmp_path)
    report_path = fixture[0]
    report = protocol.loads(report_path.read_text(encoding="utf-8"))
    model = report_path.parent / "openems-model.xml"
    tree = ET.parse(model)
    xlines = tree.getroot().find("./ContinuousStructure/RectilinearGrid/XLines")
    assert xlines is not None and xlines.text is not None
    values = xlines.text.split(",")
    values[-1] = str(float(values[-1]) + 10.0)
    xlines.text = ",".join(values)
    tree.write(model, encoding="utf-8", xml_declaration=True)
    report["model_xml"] = _artifact(model)
    report["project_model_semantics_sha256"] = native._sha256_yaml(
        {
            "case": report["normalized_case"],
            "model_xml_sha256": native._sha256_file(model),
            "mesh": report["mesh"],
        }
    )
    report.pop("report_sha256")
    report["report_sha256"] = native._sha256_yaml(report)
    report_path.write_bytes(native._canonical_bytes(report) + b"\n")

    with pytest.raises(native.NativeReassemblyError, match="physical case"):
        _verify(fixture)


def test_verified_run_adapts_to_hash_bound_benchmark_envelope(tmp_path: Path) -> None:
    verified = _verify(_make_report(tmp_path))
    body = {
        "schema": "metaclaw.native-maxwell-openems-request/2.0",
        "operating_point": {"operating_point_id": verified["operating_point_id"]},
        "frequencies_hz": verified["frequencies_hz"],
        "role": verified["role"],
        "assembly_role": verified["assembly_role"],
        "assembly_variant_id": verified["assembly_variant_id"],
        "canonical_intent_epsilon": verified["canonical_intent_epsilon"],
        "mesh_cells_per_wavelength": verified["mesh_cells_per_wavelength"],
        "fault_arrays_derived_from_clean": False,
    }
    request = {
        **body,
        "request_sha256": protocol.identity(body, max_bytes=32_000_000),
    }

    adapted = native.to_native_benchmark_run(verified, request)

    assert adapted["schema"] == "metaclaw.native-maxwell-openems-run/2.0"
    assert adapted["native_execution_verified"] is True
    assert adapted["operator_matrices_exported"] is False
    claimed = adapted.pop("report_sha256")
    assert claimed == protocol.identity(adapted, max_bytes=32_000_000)


def test_complete_run_set_allows_identical_nominal_xml_but_proves_source_split(
    tmp_path: Path,
) -> None:
    base = _verify(_make_report(tmp_path))
    runs = []
    for index, (role, binding) in enumerate(native.ROLE_BINDINGS.items()):
        assembly_role, canonical, physical, variant = binding
        run = copy.deepcopy(base)
        run.update(
            {
                "execution_id": f"{index + 1:032x}",
                "report_sha256": f"{index + 17:064x}",
                "process_receipt_sha256": f"{index + 25:064x}",
                "raw_bundle_sha256": base["raw_bundle_sha256"],
                "artifact_manifest_sha256": f"{index + 49:064x}",
                # Deterministic repeat controls may legitimately share a
                # numeric result and identical XML at the same epsilon.
                "raw_numeric_bundle_sha256": base["raw_numeric_bundle_sha256"],
                "role": role,
                "assembly_role": assembly_role,
                "assembly_variant_id": variant,
                "canonical_intent_epsilon": canonical,
                "physical_epsilon": physical,
                "assembly_source_sha256": (
                    "a" * 64 if assembly_role == "evaluator" else "b" * 64
                ),
            }
        )
        runs.append(run)

    result = native.verify_native_maxwell_run_set(runs)

    assert result["valid"] is True
    assert result["scope"]["sut_and_evaluator_assembly_sources_distinct"] is True
    assert len({run["model_xml_sha256"] for run in runs}) == 1

    broken = copy.deepcopy(runs)
    broken[-1]["topology_contract_sha256"] = "f" * 64
    with pytest.raises(native.NativeReassemblyError, match="fixed topology"):
        native.verify_native_maxwell_run_set(broken)


@pytest.mark.parametrize(
    ("family", "base", "scale", "extra"),
    [
        ("guide_length", 0.1, 0.002, {}),
        ("guide_width", 0.02, 0.001, {}),
        (
            "dielectric_slab_permittivity",
            1.5,
            0.05,
            {"slab_thickness_m": 0.01},
        ),
    ],
)
def test_all_signed_roles_recompute_one_invariant_topology_design(
    family: str, base: float, scale: float, extra: dict[str, float]
) -> None:
    designs = []
    base_counts = []
    physical_values = []
    for role, (assembly, canonical, _physical, variant) in native.ROLE_BINDINGS.items():
        case = {
            "schema": native.CASE_SCHEMA,
            "operating_point_id": f"{family}-topology",
            "role": role,
            "assembly_role": assembly,
            "assembly_variant_id": variant,
            "family": family,
            "canonical_intent_epsilon": canonical,
            "base_parameter": base,
            "parameter_scale": scale,
            "width_m": 0.02,
            "height_m": 0.01,
            "length_m": 0.1,
            "mesh_resolution_m": 0.001,
            "mesh_cells_per_wavelength": 30,
            "frequencies_hz": [10.0e9, 11.0e9, 12.0e9],
            **extra,
        }
        normalized = native._normalize_expected_case(case)
        design = {
            key: normalized[key]
            for key in (
                "nominal_width_m",
                "nominal_height_m",
                "nominal_length_m",
                "mesh_design_width_m",
                "mesh_design_height_m",
                "mesh_design_length_m",
                "mesh_design_relative_permittivity",
                "mesh_max_cell_m",
            )
        }
        designs.append(native._sha256_yaml(design))
        base_counts.append(
            tuple(
                math.ceil(
                    normalized[f"mesh_design_{axis}_m"] / normalized["mesh_max_cell_m"]
                )
                for axis in ("width", "height", "length")
            )
        )
        physical_values.append(normalized["physical_parameter"])

    assert len(set(designs)) == 1
    assert len(set(base_counts)) == 1
    assert len(set(physical_values)) > 1


def test_minus_role_fixture_replays_segment_anchored_z_topology(tmp_path: Path) -> None:
    case = _case()
    case.update(
        {
            "role": "evaluator_minus_coarse",
            "canonical_intent_epsilon": -1.0,
        }
    )

    verified = _verify(_make_report(tmp_path, case=case))
    normalized = native._normalize_expected_case(case)
    topology = native._anchored_z_mesh_contract(normalized)
    cell_sizes = np.diff(topology["lines"])

    assert verified["topology_z_anchor_indices"] == topology["anchor_indices"]
    assert verified["topology_z_segment_cell_counts"] == topology["segment_cell_counts"]
    assert verified["topology_base_cell_counts"][2] == len(topology["lines"]) - 1
    assert float(np.min(cell_sizes)) >= 0.45 * float(np.max(cell_sizes))


def test_legacy_uniform_mesh_with_inserted_anchors_is_rejected(tmp_path: Path) -> None:
    fixture = _make_report(tmp_path)
    report_path, case = fixture[:2]
    report = protocol.loads(report_path.read_text(encoding="utf-8"))
    normalized = native._normalize_expected_case(case)
    model = report_path.parent / "openems-model.xml"
    tree = ET.parse(model)
    zlines = tree.getroot().find("./ContinuousStructure/RectilinearGrid/ZLines")
    assert zlines is not None
    increment = float(normalized["mesh_resolution_m"])
    length = float(normalized["length_m"])
    legacy = list(
        native._mesh_lines(
            length,
            float(normalized["mesh_max_cell_m"]),
            design_length=float(normalized["mesh_design_length_m"]),
        )
    )
    legacy.extend(
        (
            10.0 * increment,
            15.0 * increment,
            length - 15.0 * increment,
            length - 10.0 * increment,
        )
    )
    legacy = np.asarray(sorted(set(legacy))) / native.CSXCAD_UNIT_M
    zlines.set("Qty", str(len(legacy)))
    zlines.text = ",".join(format(float(item), ".17g") for item in legacy)
    tree.write(model, encoding="utf-8", xml_declaration=True)
    report["model_xml"] = _artifact(model)
    report.pop("report_sha256")
    report["report_sha256"] = native._sha256_yaml(report)
    report_path.write_bytes(native._canonical_bytes(report) + b"\n")

    with pytest.raises(native.NativeReassemblyError, match="ZLines"):
        _verify(fixture)


def test_decimal_quantized_uniform_timestamps_pass_bounded_dft_replay() -> None:
    spacing = 5.2494312816e-12
    times = np.asarray(
        [float(format(index * spacing, ".12e")) for index in range(20_000)]
    )
    samples = np.cos(2.0 * math.pi * 17.25e9 * times)
    trace = (times, samples, np.ones_like(times))
    deltas = np.diff(times)

    spectrum, diagnostics = native._dft(trace, np.asarray([16.5e9, 17.25e9, 19.5e9]))

    assert not np.allclose(deltas, float(np.mean(deltas)), rtol=1.0e-8, atol=0.0)
    assert np.all(np.isfinite(spectrum))
    assert 1.0e-8 < diagnostics["maximum_relative_time_step_jitter"] < 1.0e-6
    assert diagnostics["maximum_time_step_phase_perturbation_rad"] < 1.0e-6
    assert diagnostics["maximum_time_step_phase_perturbation_rad"] == pytest.approx(
        2.0
        * math.pi
        * diagnostics["maximum_frequency_hz"]
        * diagnostics["maximum_absolute_time_step_deviation_s"],
        rel=1.0e-15,
    )


def test_genuine_timestamp_jitter_fails_bounded_dft_replay() -> None:
    spacing = 5.2494312816e-12
    deltas = np.full(20_000 - 1, spacing)
    deltas[10_000] += 1.0e-16
    deltas[10_001] -= 1.0e-16
    times = np.concatenate(([0.0], np.cumsum(deltas)))
    trace = (times, np.ones_like(times), np.ones_like(times))

    with pytest.raises(native.NativeReassemblyError, match="timing jitter"):
        native._dft(trace, np.asarray([19.5e9]))
