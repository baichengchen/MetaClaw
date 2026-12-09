"""Procedural EM contracts; no Desktop launch, native solve, or external data."""
from collections import Counter
import copy
import hashlib
import importlib
import json
import subprocess

import pytest

from simulation.adapters.hfss_construction import scene_families as s


@pytest.fixture(scope="module")
def catalog():
    return {"schema": "fixture", "materials": [
        {"id": "ptfe_nominal", "name": "Nominal PTFE fixture", "epsilon_r": 2.2, "loss_tangent": .0009,
         "conductivity_S_per_m": 0, "applicable_frequency_hz": [8e9, 40e9], "measurement_frequency_hz": 10e9,
         "source_url": "https://rogerscorp.com/", "source_title": "Test fixture reference, not a material admission",
         "notes": "10 GHz loss held constant; isotropic nominal model, not measured broadband dispersion"},
        {"id": "ceramic_nominal", "name": "Nominal ceramic fixture", "epsilon_r": 8.5, "loss_tangent": .001,
         "conductivity_S_per_m": 0, "applicable_frequency_hz": [2e9, 2e9], "measurement_frequency_hz": 2e9,
         "source_url": "https://americas.kyocera.com/", "source_title": "Test fixture reference, not a material admission",
         "notes": "Single 2 GHz reference; no broadband extrapolation"}]}


@pytest.fixture(scope="module")
def cases(catalog): return s.generate_specs(catalog)


def representatives(cases):
    return [next(row for row in cases if row["family"] == family) for group in s.FAMILIES.values() for family in group]


def test_deterministic_thousand_physical_cases_and_family_splits(catalog, cases):
    assert len(cases) == len({row["case_id"] for row in cases}) == len({row["geometry_sha256"] for row in cases}) == 1000
    assert Counter(row["category"] for row in cases) == {"floquet": 400, "antenna-radiation": 400, "pcb-network": 200}
    assert Counter(row["split"] for row in cases) == {"train": 500, "validation": 250, "test": 250}
    # The writer stores one bounded document per case. Compare every field
    # directly; the entire cohort exceeds the single-document codec limit.
    assert cases == s.generate_specs(catalog)
    assert cases[0]["geometry_sha256"] != s.generate_specs(catalog, seed=2)[0]["geometry_sha256"]
    for group in {row["family_split_group"] for row in cases}:
        assert len({row["split"] for row in cases if row["family_split_group"] == group}) == 1


def test_all_family_representatives_schema_adapter_and_geometry_pass(cases, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("native process invoked by static generation"))
    report = s.preflight(representatives(cases), review_initial_mesh=True)
    assert report["passed"], [(row["family"], row["problems"]) for row in report["results"] if not row["passed"]]
    assert report["native_launched"] is False and report["solve_performed"] is False
    assert all(row["adapter_compatible"] for row in report["results"])


def test_exact_point_materials_never_get_broadband_sweeps(cases):
    for row in cases:
        document = row["simir"]; record = document["metadata"]["procedural_generation"]
        study = document["studies"][0]
        for material in record["material_records"]:
            lo, hi = material["applicable_frequency_hz"]
            assert lo <= study["frequency"]["value"]*1e9 <= hi
            if lo == hi:
                assert study["sweeps"] == []
                assert document["metadata"]["label_generation_plan"]["required_frequency_hz"] == [lo]
            else:
                assert all(lo <= sweep["start"]["value"]*1e9 <= sweep["stop"]["value"]*1e9 <= hi for sweep in study["sweeps"])
            assert material["notes"]


def test_field_labels_require_all_frequencies_and_modes_not_scalar_pattern(cases):
    for row in representatives(cases):
        document = row["simir"]; plan = document["metadata"]["label_generation_plan"]
        assert plan["required_field_snapshots"] == len(plan["required_frequency_hz"])*len(plan["required_unit_incident_mode_basis"])
        assert plan["complex_fields"]["channels"] == s.CHANNELS and len(s.CHANNELS) == 12
        assert plan["training_material_provenance_admitted"] is False
        assert plan["pending_cohort_export_routes"]
        assert not any(document["metadata"]["claims"].values())
        if row["category"] == "antenna-radiation":
            assert plan["complex_far_field"]["required"]
            assert plan["complex_far_field"]["directivity_is_not_a_substitute"]
        if row["category"] == "floquet":
            assert len(plan["required_unit_incident_mode_basis"]) == 4
            assert all(not e["waveform"]["renormalize"] for e in document["excitations"])
        else:
            assert plan["complex_fields"]["near_feed_oversampling"]


@pytest.mark.parametrize("field,value", [("epsilon_r", float("nan")), ("loss_tangent", -1), ("applicable_frequency_hz", [0, 10]), ("notes", ""), ("source_url", "file:///private")])
def test_material_constants_and_reference_scope_fail_closed(catalog, field, value):
    mutated = copy.deepcopy(catalog); mutated["materials"][0][field] = value
    with pytest.raises(ValueError): s.generate_specs(mutated)


def test_port_line_and_conductor_contacts_must_match(cases):
    case = copy.deepcopy(next(row for row in cases if row["family"] == "printed_patch"))
    excitation = case["simir"]["excitations"][0]
    excitation["waveform"]["integration_line"]["end"][0] += 100
    result = s.preflight([case])
    assert not result["passed"]
    assert any("leaves" in problem for problem in result["results"][0]["problems"])


def test_positive_volume_overlap_is_rejected(cases):
    case = copy.deepcopy(next(row for row in cases if row["family"] == "ceramic_dimer"))
    frames = {frame["id"]: frame for frame in case["simir"]["frames"]}
    frames["frame_post_right"]["transform"]["translation"] = frames["frame_post_left"]["transform"]["translation"][:]
    result = s.preflight([case])
    assert not result["passed"]
    assert any("Overlapping" in problem for problem in result["results"][0]["problems"])


def test_output_files_bound_and_create_only(tmp_path, catalog, cases, monkeypatch):
    subset = [cases[0]]
    monkeypatch.setattr(s, "generate_specs", lambda *a, **k: subset)
    root = tmp_path / "new-dataset"
    manifest = s.write_dataset(root, catalog)
    assert manifest["case_count"] == 1 and not manifest["active_hfss_index_modified"]
    entry = manifest["cases"][0]["input"]
    assert hashlib.sha256((root/entry["path"]).read_bytes()).hexdigest() == entry["sha256"]
    assert s.data_protocol.loads((root/entry["path"]).read_bytes()) == subset[0]["simir"]
    with pytest.raises(FileExistsError): s.write_dataset(root, catalog)
    assert (root/"generation-manifest.yaml").exists()


def test_import_remains_inert(monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("launch during import"))
    importlib.reload(s)
