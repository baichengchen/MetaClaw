"""Focused compiler, native-helper fixture and gate tests; no AEDT execution."""
from copy import deepcopy
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from metaclaw_core.antenna_scene import validate_scene
from simulation.simir.antenna_scene import build_antenna_scene
from simulation.adapters.hfss_construction import canonical_design, antenna_rf
from simulation.adapters.hfss_construction.backend import load_backend
from simulation.adapters.hfss_construction.discrete_resources import from_study
from simulation import hfss_license_gate as gate
from simulation.antenna_hfss import HfssAntennaAdapter
from simulation.simir.validate import validate_simir


def scene():
    return validate_scene({"schema": "metaclaw.antenna-scene/1", "id": "dipole", "revision": 1,
        "name": "Planar one-port antenna fixture", "units": "m", "provenance": {"preset": "custom"},
        "materials": [{"id": "support", "epsilon_r": 2.5, "mu_r": 1, "loss": {"kind": "conductivity", "sigma_s_m": .002}}],
        "dielectrics": [{"id": "board", "material_id": "support", "bounds_m": [-.02,.02,-.01,.01,-.001,0]}],
        "conductors": [{"id": "positive", "kind": "sheet", "role": "fixed", "bounds_m": [.001,.01,-.001,.001,0,0]},
                       {"id": "negative", "kind": "sheet", "role": "fixed", "bounds_m": [-.01,-.001,-.001,.001,0,0]},
                       {"id": "extension", "kind": "sheet", "role": "design", "bounds_m": [.01,.015,-.001,.001,0,0]}],
        "initial_conductor_ids": ["extension"],
        "ports": [{"id": "feed", "type": "lumped", "reference_ohm": 50, "positive_conductor_ids": ["positive"],
                   "negative_conductor_ids": ["negative"], "sheet_bounds_m": [-.001,.001,-.001,.001,0,0],
                   "integration_line_m": [[.001,0,0],[-.001,0,0]], "deembed_m": 0}],
        "frequencies_hz": [2.4e9,2.43e9,2.5e9],
        "targets": [{"id": "band", "start_hz": 2.4e9,"stop_hz": 2.5e9,"max_s11_db": -10,"weight": 1}],
        "mesh": {"axes_m": {axis: [i*.005 for i in range(-12,13)] for axis in "xyz"}, "pml_cells": 2},
        "boundary": {"type": "open", "padding_m": .032}})


def compiled(value=None, ids=None):
    value = scene() if value is None else value
    return build_antenna_scene({"scene": value, "candidate": {"id": "candidate", "conductor_ids": value["initial_conductor_ids"] if ids is None else ids}}, created_at="2026-09-20T00:00:00.000Z")


def run_verification(monkeypatch, source, conductor_ids, adapter):
    from simulation import antenna_hfss
    from simulation.test_antenna_hfss_verification_worker import FakeStdin, FakeStdout

    monkeypatch.setattr(antenna_hfss, "HfssAntennaAdapter", lambda: adapter)
    stdin, stdout = FakeStdin(), FakeStdout()
    stdin.push({"command": "evaluate", "protocol": antenna_hfss.VERIFICATION_PROTOCOL,
                "job_id": "studio-verification", "scene": source,
                "candidate": {"id": "candidate", "conductor_ids": conductor_ids},
                "settings": {}, "output_dir": "unused"})
    try:
        assert antenna_hfss.verification_worker(stdin, stdout) == 0
    finally:
        stdin.push("")
    return stdout.events()


def test_verification_tracks_managed_host_phases(monkeypatch):
    from simulation.test_antenna_hfss_verification_worker import FakeAdapter

    def evaluate(emit, cancellation):
        for phase in ("initial_license", "late_admission", "native_start", "native_build",
                      "native_solve", "native_exports", "native_cleanup", "terminal_check"):
            emit({"schema": "metaclaw.hfss-progress/2", "phase": phase, "diagnosticOnly": True})
        return {"solver": "ansys_pyaedt"}

    events = run_verification(monkeypatch, scene(), ["extension"], FakeAdapter(evaluate=evaluate))
    phases = {event["phase"]: index for index, event in enumerate(events) if event["event"] == "phase"}
    native = {event["value"]["phase"]: index for index, event in enumerate(events)
              if event["event"] == "native_progress"}
    assert list(phases) == ["preflight_license", "construction", "adaptive_solve", "result_verification"]
    assert native["late_admission"] < phases["construction"] < native["native_start"]
    assert native["native_build"] < phases["adaptive_solve"] < native["native_solve"]
    assert native["native_solve"] < phases["result_verification"] < native["native_exports"]
    assert events[-1]["event"] == "succeeded"


@pytest.mark.parametrize(("selected", "admitted"), [([], True), (["extension"], False)])
def test_verification_checks_only_the_recorded_candidate_geometry(monkeypatch, selected, admitted):
    from simulation.test_antenna_hfss_verification_worker import FakeAdapter

    source = scene()
    source["conductors"][-1]["bounds_m"][4:] = [.001, .001]
    adapter = FakeAdapter()
    events = run_verification(monkeypatch, source, selected, adapter)
    assert adapter.evaluated is admitted
    assert events[-1]["event"] == ("succeeded" if admitted else "failed")
    if not admitted:
        assert "coplanar with the lumped port" in events[-1]["error"]


def test_verification_refuses_a_detached_substrate(monkeypatch):
    from simulation.test_antenna_hfss_verification_worker import FakeAdapter

    source = scene()
    source["dielectrics"][0]["bounds_m"][5] = -.0005
    adapter = FakeAdapter()
    events = run_verification(monkeypatch, source, ["extension"], adapter)
    assert not adapter.evaluated
    assert events[-1]["event"] == "failed"
    assert "one dielectric substrate" in events[-1]["error"]


@pytest.mark.parametrize("registration", ["yaml", "json", None])
def test_capabilities_uses_managed_runtime_registration_selection(registration, tmp_path, monkeypatch):
    from simulation import antenna_hfss
    from metaclaw_hfss.runtime import design_host

    monkeypatch.setattr(antenna_hfss, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(design_host, "REPO", tmp_path)
    executable = tmp_path / "ansysedt.exe"
    executable.write_bytes(b"presence-only fixture")
    monkeypatch.setattr(gate, "CANONICAL_AEDT_EXECUTABLE", executable)
    if registration:
        record = tmp_path / ".metaclaw" / "hfss" / ("runtime-registration." + registration)
        record.parent.mkdir(parents=True)
        record.write_text("presence-only fixture", encoding="utf-8")

    # Capabilities checks discovery only; native admission still validates the
    # selected versioned registration and immutable profile before any launch.
    readiness = HfssAntennaAdapter().capabilities(scene(), {})
    assert readiness["ready"] is bool(registration)
    assert any("registration is absent" in item for item in readiness["requirements"]) is (registration is None)


@pytest.mark.parametrize("change", ["faces", "diagonal", "excitation"])
def test_untranslated_physics_is_rejected_before_hfss_launch(change, tmp_path):
    value = scene()
    if change == "faces":
        value["boundary"] = {"type": "faces", "padding_m": .032,
                             "faces": {axis + side: "pml" for axis in "xyz" for side in ("_low", "_high")}}
        value["boundary"]["faces"]["x_low"] = "pec"
    elif change == "diagonal":
        value["materials"][0].pop("epsilon_r")
        value["materials"][0]["epsilon_r_diagonal"] = [2.5, 2.6, 2.7]
    else:
        value["excitations"] = [{"id": "drive", "kind": "lumped_current", "port_id": "feed",
                                 "amplitude_a": .02, "phase_rad": .25}]
    value = validate_scene(value)
    adapter = HfssAntennaAdapter()
    readiness = adapter.capabilities(value, {})
    assert readiness["ready"] is False
    assert any(("exterior faces" if change == "faces" else
                "scalar permittivity" if change == "diagonal" else
                "independent excitation") in reason for reason in readiness["requirements"])
    with pytest.raises(ValueError, match="HFSS antenna route"):
        compiled(value)
    with pytest.raises(ValueError, match="HFSS antenna route"):
        adapter.evaluate(value, {"id": "candidate", "conductor_ids": value["initial_conductor_ids"]},
                         {}, tmp_path, lambda _: None, None)
    assert list(tmp_path.iterdir()) == []


def test_exact_scene_candidate_and_material_law_reconstruction():
    result = compiled(); doc = result["simir"]
    assert not validate_simir(doc)
    assert canonical_design.validate_design(doc, rebuild=True)["kind"] == "antenna_scene"
    assert doc == compiled()["simir"]
    assert doc["materials"][0]["domains"]["em"]["conductivity"]["value"] == .002
    assert doc["materials"][0]["domains"]["em"]["loss_tangent"]["value"] == 0
    assert len(compiled(ids=[])["simir"]["nodes"]) == len(doc["nodes"])-1
    assert doc["excitations"][0]["waveform"]["integration_line"] == {"start": [1,0,0], "end": [-1,0,0]}
    drift = deepcopy(doc); drift["nodes"][0]["geometry"]["parameters"]["size"][0] *= 2
    with pytest.raises(ValueError, match="exact parameterized"):
        canonical_design.validate_design(drift, rebuild=True)


def test_compact_oriented_geometry_preserves_xyz_not_a_planar_proxy():
    value = scene()
    value["conductors"].append({"id": "side", "kind": "sheet", "role": "design", "bounds_m": [.015,.015,-.001,.001,0,.005]})
    value["initial_conductor_ids"].append("side")
    result = compiled(value)
    node = next(n for n in result["simir"]["nodes"] if n["id"] == result["object_mapping"]["side"])
    assert node["geometry"] == {"kind": "plane", "parameters": {"size": [2,5], "orientation": "YZ"}}
    backend = load_backend()
    assert backend.frequency_sweep_errors(result["simir"]) == []
    assert backend.lumped_port_spec(result["simir"]["excitations"][0], result["simir"], {f["id"]: f for f in result["simir"]["frames"]}, "mm") is not None


def test_solid_pec_uses_six_exact_native_box_faces_and_preserves_thickness():
    value=scene()
    for conductor in value["conductors"]:
        conductor["kind"]="solid";conductor["bounds_m"][5]=18e-6
    result=compiled(value);doc=result["simir"]
    assert not validate_simir(doc)
    assert not load_backend().source_boundary_lowering_errors(doc)
    pec=[b for b in doc["boundaries"] if b["kind"]=="pec"]
    assert len(pec)==18 and {b["properties"]["side"] for b in pec}=={"x_min","x_max","y_min","y_max","z_min","z_max"}
    for row in value["conductors"]:
        node=next(n for n in doc["nodes"] if n["id"]==result["object_mapping"][row["id"]])
        assert node["geometry"]["parameters"]["size"][2]==pytest.approx(.018)


def test_exact_frequency_helper_calls_setup_api_without_dropping_first_point():
    doc = compiled()["simir"]; study = doc["studies"][0]
    captured = []
    def create(**kwargs):
        captured.append(deepcopy(kwargs)); kwargs["freq"].pop(0)
        return SimpleNamespace(name=kwargs["name"])
    setup = SimpleNamespace(name=study["id"], create_single_point_sweep=create)
    result = load_backend().apply_frequency_sweeps(SimpleNamespace(), setup, study)
    assert captured[0]["freq"] == scene()["frequencies_hz"]
    assert result[0]["frequencies_hz"] == scene()["frequencies_hz"]
    assert from_study(study, excitation_count=1)["frequency_hz"] == scene()["frequencies_hz"]


def test_actual_translation_and_all_construction_preconditions(tmp_path):
    from simulation.adapters.hfss_adapter import HfssPyaedtAdapter
    doc = compiled()["simir"]
    result = HfssPyaedtAdapter().translate(doc, tmp_path/"translated")
    assert result.success, result
    backend = load_backend()
    for name in ("setup_frequency_errors", "parameter_contract_errors", "frequency_sweep_errors", "setup_sweep_reference_errors", "port_excitation_errors", "transform_errors", "boolean_relation_errors", "mesh_refinement_errors", "material_definition_errors", "material_reference_errors", "source_boundary_lowering_errors"):
        assert not getattr(backend, name)(doc), name
    assert backend.geometry_lowering_errors(doc, input_dir=tmp_path) == []
    frames={f["id"]:f for f in doc["frames"]}
    contract = backend.setup_lowering_contracts_payload(doc)
    assert contract["valid"]
    assert contract["frequency_sweep_contracts"][0]["freq"] == scene()["frequencies_hz"]


@pytest.mark.parametrize("frequencies", [[2.4e9], [2.4e9,2.41e9,2.5e9]])
def test_exact_rosters_include_single_or_nonuniform_samples(frequencies):
    value=scene(); value["frequencies_hz"]=frequencies
    value["targets"][0].update(start_hz=frequencies[0], stop_hz=frequencies[-1])
    doc=compiled(value)["simir"]
    assert validate_simir(doc) == []
    assert load_backend().frequency_sweep_errors(doc) == []


@pytest.mark.parametrize("change", ["duplicate", "reverse", "nonfinite", "ambiguous", "interpolating"])
def test_generated_sweep_validator_rejects_invalid_or_ambiguous_roster(change):
    doc=compiled()["simir"]; sweep=doc["studies"][0]["sweeps"][0]
    if change == "duplicate": sweep["frequencies"][1] = sweep["frequencies"][0]
    if change == "reverse": sweep["frequencies"].reverse()
    if change == "nonfinite": sweep["frequencies"][0]["value"] = float("nan")
    if change == "ambiguous": sweep["points"] = 3
    if change == "interpolating": sweep["sweep_type"] = "Interpolating"
    assert load_backend().frequency_sweep_errors(doc)
    assert validate_simir(doc)


def test_antenna_authority_is_distinct_and_not_transferable_to_old_families(tmp_path):
    doc=compiled()["simir"]
    scope=canonical_design.scope_for(doc,json.dumps(doc).encode(),tmp_path/"case.aedt")
    assert scope["operation_mode"] == gate.CANONICAL_ANTENNA_SCENE_SOLVE_PURPOSE
    assert gate.normalize_canonical_design_solve_scope(scope) == scope
    for mutation in ("purpose", "family"):
        bad=deepcopy(scope)
        if mutation == "purpose": bad["operation_mode"]=gate.CANONICAL_DESIGN_SOLVE_PURPOSE
        else: bad["source_scope"]["design_kind"]="hollow_cube_unit_cell"
        with pytest.raises(gate.LicenseGateError): gate.normalize_canonical_design_solve_scope(bad)
    assert canonical_design.s11_source_binding("antenna_scene", ["P1", "Lumped Port"])["native_source_order"] == ["P1"]
    with pytest.raises(ValueError): canonical_design.s11_source_binding("antenna_scene", ["P1","Lumped Port","P2","Lumped Port"])


def test_cancelled_evaluation_never_enters_profile_or_native_host(tmp_path):
    event=Event(); event.set()
    with pytest.raises(InterruptedError):
        HfssAntennaAdapter().evaluate(scene(), {"id":"base","conductor_ids":[]}, {}, tmp_path, lambda _:None, event)
    assert list(tmp_path.iterdir()) == []


def test_profile_cancellation_precedes_any_profile_reads():
    from metaclaw_hfss.runtime.managed_runtime import verify_profile
    def stop(): raise InterruptedError("deadline")
    with pytest.raises(InterruptedError, match="deadline"): verify_profile(None, check_cancel=stop)


@pytest.mark.parametrize("mutation", [None, "missing", "duplicate", "wrong_frequency", "interpolating"])
def test_serialized_native_sweep_readback_is_exact(mutation, tmp_path):
    names=["AnsoftProject","HFSSModel","AnalysisSetup","SolveSetups","study_design","Sweeps","DesignSweep"]
    rows=[f"$begin '{name}'" for name in names]
    rows += ["Type='Discrete'", "IsEnabled=true", "RangeType='SinglePoints'", "RangeStart='2.4GHz'", "RangeEnd='2.4GHz'", "$begin 'SweepRanges'"]
    for frequency in (2.43,2.5):
        rows += ["$begin 'Subrange'", "RangeType='SinglePoints'", f"RangeStart='{frequency}GHz'", f"RangeEnd='{frequency}GHz'", "$end 'Subrange'"]
    rows += ["$end 'SweepRanges'"]+[f"$end '{name}'" for name in reversed(names)]
    text="\n".join(rows)
    if mutation=="missing": text=text.replace("$begin 'Subrange'\nRangeType='SinglePoints'\nRangeStart='2.43GHz'\nRangeEnd='2.43GHz'\n$end 'Subrange'", "")
    if mutation=="duplicate": text=text.replace("2.43GHz", "2.4GHz")
    if mutation=="wrong_frequency": text=text.replace("2.43GHz", "2.44GHz")
    if mutation=="interpolating": text=text.replace("Type='Discrete'", "Type='Interpolating'")
    path=tmp_path/"native.aedt";path.write_text(text)
    if mutation:
        with pytest.raises(ValueError):antenna_rf.verify_saved_sweep(path,scene()["frequencies_hz"])
    else:
        assert antenna_rf.verify_saved_sweep(path,scene()["frequencies_hz"])["verified"]


def test_declared_air_padding_reaches_native_api_and_is_measured():
    doc=compiled()["simir"]; captured=[]
    modeler=SimpleNamespace(object_names=["antenna"])
    boundary=SimpleNamespace(name="open_radiation", type="Radiation")
    region=SimpleNamespace(name="Region", id=2, object_type="Solid", material_name="vacuum", bounding_box=[-52,-42,-33,52,42,32])
    class Modeler:
        object_names=["antenna"]
        def create_air_region(self, **kwargs):
            captured.append(kwargs);self.object_names.append("Region");return region
        def __getitem__(self, name):return region
    hfss=SimpleNamespace(modeler=Modeler(), boundaries=[])
    def radiation(*args, **kwargs): hfss.boundaries.append(boundary);return boundary
    hfss.assign_radiation_boundary_to_objects=radiation
    result=load_backend().create_open_region_boundaries(hfss,doc)
    assert result[0]["region_bounding_box"]==region.bounding_box
    assert captured==[{key:"32.0mm" for key in ("x_pos","x_neg","y_pos","y_neg","z_pos","z_neg")} | {"is_percentage":False}]


@pytest.mark.parametrize("failure", [None, "wrong_frequency", "contradiction", "wrong_units", "nonfinite"])
def test_native_complex_export_requires_actual_bound_s_and_z(failure, tmp_path):
    doc=compiled()["simir"]; captured=[]
    class Data:
        units_sweeps={"Freq":"GHz"}; units_data={"Z(P1,P1)":"ohm" if failure!="wrong_units" else "mohm"}
        def get_expression_data(self, expression, *, formula, **kwargs):
            x=[2.4,2.43,2.5]
            if failure=="wrong_frequency": x[0]=2.3
            value=0 if expression.startswith("S") else 50
            if failure=="contradiction" and expression.startswith("Z"): value=100
            if failure=="nonfinite": value=float("nan")
            return x,[value if formula=="real" else 0]*3
    post=SimpleNamespace(get_solution_data=lambda **kwargs:Data())
    args=(SimpleNamespace(post=post),doc,"study_design",{"native_source_order":["P1"]},tmp_path/"rf.json",SimpleNamespace(write_json_create_once=lambda p,v:captured.append(v)))
    if failure:
        with pytest.raises(ValueError): antenna_rf.export(*args)
        assert not any(item.get('schema') == antenna_rf.SCHEMA for item in captured)
    else:
        result=antenna_rf.export(*args)
        assert result["s11"]==[[0,0]]*3 and result["impedance_ohm"]==[[50,0]]*3
        assert result["scene"]==scene()
