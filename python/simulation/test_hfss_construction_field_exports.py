"""Fake-native orchestration with the real twelve-channel exporter/parser."""
from __future__ import annotations

import copy
import hashlib
from simulation.adapters.hfss_construction import data_protocol as native_data
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import field_exports as exports
from simulation.adapters.hfss_construction.backend import load_backend


@pytest.fixture
def source():
    return {"units": {"length": "mm"}, "frames": [], "nodes": [],
            "metadata": {"assumption_ledger": {"materials": "Nominal test values"}},
            "excitations": [{"id": "port1", "kind": "lumped_port"}, {"id": "port2", "kind": "lumped_port"}],
            "studies": [{"id": "Setup1", "kind": "fem_frequency_domain", "frequency": {"value": 8, "unit": "GHz"},
                         "sweeps": [{"name": "Sweep1", "start": 8, "stop": 9, "unit": "GHz", "points": 2,
                                     "sweep_type": "Discrete", "save_fields": True}]}]}


def request(source, *, band=True):
    return {"schema": exports.REQUEST_SCHEMA, "encoding": native_data.ENCODING, "source_simir_sha256": exports._digest(source),
            "study_id": "Setup1", "solution": "Setup1 : Sweep1" if band else "Setup1 : LastAdaptive",
            "frequencies_hz": [8e9, 9e9] if band else [8e9], "project_name": "model", "design_name": "Model",
            "native_port_names": {"port1": "port1", "port2": "port2"}, "grid_scope": "Small test air grid",
            "grid": {"unit": "mm", "coordinate_system": "Global", "origin": [0, 0, 1],
                     "spacing": [1, 1, 1], "counts": [2, 2, 2]}}


class SolutionData:
    def __init__(self):
        self.frequency_hz = [8e9, 9e9]
        self.expressions = ["S(port1:1,port1:1)"]
        self.variables = []
        self.unit = "GHz"
        self.si_multiplier = 1

    def GetDesignVariableNames(self): return self.variables
    def GetDataExpressions(self): return self.expressions
    def GetSweepNames(self): return ["Freq"]
    def GetSweepUnits(self, name): return self.unit
    def GetSweepValues(self, name, si):
        assert name == "Freq"
        return [value * self.si_multiplier if si else value / 1e9 for value in self.frequency_hz]


class FieldsReporter:
    def __init__(self, owner):
        self.owner = owner
        self.names = set()
        self.current = None
        self.calls = []
        self.nonfinite = False
        self.drift_source = False
        self.header_unit = 'meter'
        self.missing_one = False

    def CalcStack(self, value): pass
    def EnterQty(self, value): self.quantity = value
    def CalcOp(self, value): pass
    def DoesNamedExpressionExists(self, value): return value in self.names
    def AddNamedExpression(self, value, category): self.names.add(value)
    def DeleteNamedExpr(self, values): self.names.difference_update(values)
    def CopyNamedExprToStack(self, value): self.current = value

    def ExportOnGrid(self, path, start, stop, step, solution, variations, options, kind, center, flag):
        self.calls.append((path, solution, variations, options))
        def metres(values):
            suffix = "m" if self.owner.modeler.model_units == "meter" else "mm"
            assert all(value.endswith(suffix) for value in values)
            return [float(value[:-len(suffix)]) / (1 if suffix == "m" else 1000) for value in values]
        start, stop, step = map(metres, (start, stop, step))
        assert options[options.index("PtInSI:=") + 1] is True
        counts = [round((stop[i]-start[i])/step[i])+1 for i in range(3)]
        header = ("Grid Output Min: [%.17gmeter %.17gmeter %.17gmeter] Max: [%.17gmeter %.17gmeter %.17gmeter] "
                  "Grid Size: [%.17gmeter %.17gmeter %.17gmeter]" % (*start, *stop, *step))
        if self.header_unit != 'meter':
            header = ("Grid Output Min: [%.17gmm %.17gmm %.17gmm] Max: [%.17gmm %.17gmm %.17gmm] "
                      "Grid Size: [%.17gmm %.17gmm %.17gmm]" % tuple(v/(0.0254 if self.header_unit == 'in' else .001) for v in (*start,*stop,*step)))
            header = header.replace('mm',self.header_unit)
        lines = [header, f'X, Y, Z, Scalar data "{self.current}"']
        source_index = 1 if self.owner.powers["port1"] == "1W" else 2
        value = float(variations[1][:-2]) / 1e9 + source_index
        for x in range(counts[0]):
            for y in range(counts[1]):
                for z in range(counts[2]):
                    field = "nan" if self.nonfinite else str(value)
                    if self.missing_one and (x,y,z)==(0,0,0):field='nan'
                    lines.append("%.17e %.17e %.17e %s" % (start[0]+x*step[0], start[1]+y*step[1], start[2]+z*step[2], field))
        Path(path).write_text("\n".join(lines)+"\n", encoding="ascii")
        if self.drift_source:
            self.owner.powers["port1"] = "2W"


class NativeHfss:
    def __init__(self, root):
        self.data = SolutionData()
        self.fields = FieldsReporter(self)
        self.powers = {"port1": "0W", "port2": "0W"}
        self.phases = ["0deg", "0deg"]
        self.post_processing = False
        self.edit_calls = []
        self.report_calls = []
        self.oproject = SimpleNamespace(GetName=lambda: "model", GetPath=lambda: str(root))
        self.odesign = SimpleNamespace(GetName=lambda: "Model", GetDesignType=lambda: "HFSS",
                                       GetSolutionType=lambda: "HFSS Modal Network", GetVariables=lambda: [], GetModule=self.module)
        self.osolution = SimpleNamespace(GetAllSources=lambda: ["port1", "port2"], GetAllSourceModes=lambda: ["1", "1"],
                                         GetAllSourceMagnitudes=lambda: list(self.powers.values()), GetAllSourcePhases=lambda: self.phases,
                                         GetIncludePortPostProcessing=lambda: self.post_processing)
        self.modeler = SimpleNamespace(model_units="mm")
        self.modeler.oeditor = SimpleNamespace(GetModelUnits=lambda: self.modeler.model_units)

    def report(self, *args):
        self.report_calls.append(args)
        return [self.data]

    def module(self, name):
        if name == "FieldsReporter": return self.fields
        if name == "ReportSetup": return SimpleNamespace(GetSolutionDataPerVariation=self.report)
        if name == "BoundarySetup": return SimpleNamespace(GetExcitations=lambda: ["port1:1", "Lumped Port", "port2:1", "Lumped Port"])
        raise AssertionError(name)

    def edit_sources(self, assignment, **kwargs):
        self.edit_calls.append(copy.deepcopy(assignment))
        self.powers = {name: assignment[name+":1"][0] for name in ("port1", "port2")}
        self.phases = [assignment[name+":1"][1] for name in ("port1", "port2")]
        self.post_processing = kwargs["include_port_post_processing"]
        return True


def bound(path):
    raw = path.read_bytes()
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw)}


def solve_evidence(root, source, req):
    project = root / "model.aedt"
    native = root / "native-solve.yaml"
    result = root / "solution.asol"
    project.write_bytes(b"fake test project; no actual solve")
    native.write_text(native_data.dumps({"convergence": {"accepted": False, "reason": "Synthetic unconverged diagnostic"}}))
    result.write_bytes(b"fake test result; no actual solve")
    return {"source_simir_sha256": exports._digest(source), "solution": req["solution"], "project_file": bound(project),
            "native_solve_record": bound(native), "result_artifacts": [bound(result)], "convergence_json_pointer": "/convergence"}


def test_plan_full_frequency_source_product_and_input_immutability(source):
    req = request(source)
    before = copy.deepcopy((source, req))
    plan = exports.plan_exports(source, req, backend=load_backend())
    assert [(row["frequency_hz"], row["source_id"]) for row in plan["cases"]] == [(8e9,"port1"),(8e9,"port2"),(9e9,"port1"),(9e9,"port2")]
    assert plan["scalar_file_count"] == 48
    assert (source, req) == before


@pytest.mark.parametrize("fault", ["duplicate_frequency", "outside_sweep", "interpolating", "fields_not_saved", "unknown_source", "wrong_source_hash", "wrong_setup", "rotated_grid"])
def test_plan_rejects_unbound_or_unsupported_requests(source, fault):
    req = request(source)
    if fault == "duplicate_frequency": req["frequencies_hz"] = [8e9,8e9]
    elif fault == "outside_sweep": req["frequencies_hz"] = [8.5e9]
    elif fault == "interpolating": source["studies"][0]["sweeps"][0]["sweep_type"] = "Interpolating"
    elif fault == "fields_not_saved": source["studies"][0]["sweeps"][0]["save_fields"] = False
    elif fault == "unknown_source": req["native_port_names"].pop("port2")
    elif fault == "wrong_setup": req["solution"] = "Other : Sweep1"
    elif fault == "rotated_grid": req["grid"]["coordinate_system"] = "Local"
    req["source_simir_sha256"] = "0"*64 if fault == "wrong_source_hash" else exports._digest(source)
    with pytest.raises(ValueError): exports.plan_exports(source, req, backend=load_backend())


@pytest.mark.parametrize('header_unit',['meter','mm','in'])
def test_actual_backend_exports_every_pair_and_retains_unconverged_evidence_without_admission(tmp_path, source, header_unit):
    req = request(source)
    evidence = solve_evidence(tmp_path, source, req)
    hfss = NativeHfss(tmp_path)
    hfss.fields.header_unit = header_unit
    before = copy.deepcopy(source)
    result = exports.export_unit_basis_fields(hfss, source, req, output_root=tmp_path/"exports", solve_evidence=evidence, backend=load_backend())
    assert result["status"] == "all_requested_bundles_exported"
    assert len(result["cases"]) == 4 and len(hfss.fields.calls) == 48
    assert len(hfss.edit_calls) == 4  # After-export checks do not reapply/repair sources.
    assert result["solve_binding"]["convergence_subrecord"]["accepted"] is False
    assert result["training_admitted"] is result["solve_performed"] is False
    assert result["phase_convention"] == "native_hfss_unverified"
    assert all(len(case["files"]) == 12 and case["source_after_export"]["readback_only"] for case in result["cases"])
    assert len({record["quantity_name"] for case in result["cases"] for record in case["files"]}) == 48
    assert result["native_frequencies"]["native_frequency_hz"] == [8e9,9e9]
    assert source == before


def test_unknown_grid_header_units_do_not_pass_as_si(tmp_path,source):
    req=request(source);evidence=solve_evidence(tmp_path,source,req);hfss=NativeHfss(tmp_path)
    hfss.fields.header_unit='unknown'
    with pytest.raises(exports.FieldExportFailure,match='explicit AEDT length'):
        exports.export_unit_basis_fields(hfss,source,req,output_root=tmp_path/'exports',solve_evidence=evidence,backend=load_backend())


def test_explicit_masked_bundle_roundtrips_without_fabricating_conductor_fields(tmp_path,source):
    from metaclaw_hfss.preparation import solution_format as fmt
    req=request(source);req['field_value_policy']='retain_nan_with_validity_mask'
    evidence=solve_evidence(tmp_path,source,req);hfss=NativeHfss(tmp_path)
    hfss.fields.header_unit='mm';hfss.fields.missing_one=True
    result=exports.export_unit_basis_fields(hfss,source,req,output_root=tmp_path/'exports',solve_evidence=evidence,backend=load_backend())
    report=tmp_path/'exports/export-report.yaml'
    snapshots=list(fmt.field_snapshots(report,hashlib.sha256(report.read_bytes()).hexdigest()))
    assert len(snapshots)==4 and snapshots[0].valid_points.tolist()==[False]+[True]*7
    semantics=result['cases'][0]['semantic_validation']
    assert semantics['all_values_finite'] is False and semantics['undefined_point_count']==1
    assert semantics['physical_domain_classification_verified'] is False
    assert (tmp_path/'exports/f0000_p0000-source-before.yaml').is_file()
    output=fmt.write_solution(tmp_path/'masked.h5',identity={'item_key':'fixture','target_index':0},scene={},snapshots=snapshots)
    assert fmt.inspect_solution(output['path'])['availability']['field_snapshot_count']==4


def test_all_nan_fields_still_fail_even_with_explicit_mask_request(tmp_path,source):
    req=request(source);req['field_value_policy']='retain_nan_with_validity_mask'
    evidence=solve_evidence(tmp_path,source,req);hfss=NativeHfss(tmp_path);hfss.fields.nonfinite=True
    with pytest.raises(exports.FieldExportFailure,match='no defined samples'):
        exports.export_unit_basis_fields(hfss,source,req,output_root=tmp_path/'exports',solve_evidence=evidence,backend=load_backend())


def test_field_grid_m_accepts_native_meter_without_rescaling_source_grid(tmp_path, source):
    source["units"]["length"] = "m"
    req = request(source, band=False)
    req["grid"].update(unit="m", origin=[0, 0, .001], spacing=[.001, .001, .001])
    before = copy.deepcopy((source, req))
    evidence = solve_evidence(tmp_path, source, req)
    hfss = NativeHfss(tmp_path)
    hfss.modeler.model_units = "meter"
    result = exports.export_unit_basis_fields(hfss, source, req, output_root=tmp_path/"exports", solve_evidence=evidence, backend=load_backend())
    assert result["native_model_length_unit"] == "meter" and result["source_grid_length_unit"] == "m"
    assert len(result["cases"]) == 2 and len(hfss.fields.calls) == 24
    assert (source, req) == before


def test_field_export_wrong_native_length_scale_fails_before_source_edit(tmp_path, source):
    req = request(source)
    evidence = solve_evidence(tmp_path, source, req)
    hfss = NativeHfss(tmp_path)
    hfss.modeler.oeditor.GetModelUnits = lambda: "meter"
    with pytest.raises(RuntimeError, match="length unit"):
        exports.export_unit_basis_fields(hfss, source, req, output_root=tmp_path/"exports", solve_evidence=evidence, backend=load_backend())
    assert not hfss.edit_calls and not hfss.fields.calls
    assert not (tmp_path/"exports").exists()


@pytest.mark.parametrize("fault", ["missing_frequency", "wrong_SI_scale", "multiple_variations", "variables", "wrong_expression"])
def test_native_frequency_checks_precede_source_edits_and_exports(tmp_path, source, fault):
    req = request(source)
    evidence = solve_evidence(tmp_path, source, req)
    hfss = NativeHfss(tmp_path)
    if fault == "missing_frequency": hfss.data.frequency_hz = [8e9]
    elif fault == "wrong_SI_scale": hfss.data.si_multiplier = .001
    elif fault == "multiple_variations": hfss.report = lambda *args: [hfss.data, hfss.data]
    elif fault == "variables": hfss.data.variables = ["length"]
    elif fault == "wrong_expression": hfss.data.expressions = ["S(port2:1,port2:1)"]
    with pytest.raises(exports.FieldExportFailure):
        exports.export_unit_basis_fields(hfss, source, req, output_root=tmp_path/"exports", solve_evidence=evidence, backend=load_backend())
    assert not hfss.edit_calls and not hfss.fields.calls
    assert (tmp_path/"exports/export-failure.yaml").is_file()


@pytest.mark.parametrize("fault", ["nonfinite", "drift_source"])
def test_export_nonfinite_values_and_source_drift_preserve_failure_without_completed_manifest(tmp_path, source, fault):
    req = request(source, band=False)
    evidence = solve_evidence(tmp_path, source, req)
    hfss = NativeHfss(tmp_path)
    setattr(hfss.fields, fault, True)
    with pytest.raises(exports.FieldExportFailure):
        exports.export_unit_basis_fields(hfss, source, req, output_root=tmp_path/"exports", solve_evidence=evidence, backend=load_backend())
    assert not (tmp_path/"exports/export-report.yaml").exists()
    assert (tmp_path/"exports/export-failure.yaml").exists()
    assert len(hfss.edit_calls) == 1


@pytest.mark.parametrize("fault", ["evidence_tampered", "convergence_missing", "wrong_project_path", "existing_output"])
def test_wrong_evidence_or_target_rejected_before_native_mutation(tmp_path, source, fault):
    req = request(source)
    evidence = solve_evidence(tmp_path, source, req)
    hfss = NativeHfss(tmp_path)
    output = tmp_path/"exports"
    if fault == "evidence_tampered": (tmp_path/"solution.asol").write_bytes(b"changed")
    elif fault == "convergence_missing": evidence["convergence_json_pointer"] = "/absent"
    elif fault == "wrong_project_path": hfss.oproject.GetPath = lambda: str(tmp_path/"other")
    elif fault == "existing_output": output.mkdir()
    with pytest.raises((ValueError, RuntimeError, KeyError)):
        exports.export_unit_basis_fields(hfss, source, req, output_root=output, solve_evidence=evidence, backend=load_backend())
    assert not hfss.edit_calls and not hfss.fields.calls


def test_partial_bundle_failure_preserves_completed_case_receipt(tmp_path, source):
    req = request(source)
    evidence = solve_evidence(tmp_path, source, req)
    hfss = NativeHfss(tmp_path)
    original = hfss.fields.ExportOnGrid
    def fail_second_bundle(*args):
        hfss.fields.nonfinite = len(hfss.fields.calls) >= 12
        return original(*args)
    hfss.fields.ExportOnGrid = fail_second_bundle
    with pytest.raises(exports.FieldExportFailure) as caught:
        exports.export_unit_basis_fields(hfss, source, req, output_root=tmp_path/"exports", solve_evidence=evidence, backend=load_backend())
    assert len(caught.value.report["cases"]) == 1
    assert (tmp_path/"exports/f0000_p0000.yaml").is_file()
    assert not (tmp_path/"exports/export-report.yaml").exists()


def test_evidence_change_during_export_prevents_final_completion(tmp_path, source):
    req = request(source, band=False)
    evidence = solve_evidence(tmp_path, source, req)
    hfss = NativeHfss(tmp_path)
    original = hfss.fields.ExportOnGrid
    def change_retained_evidence(*args):
        original(*args)
        if len(hfss.fields.calls) == 24:
            (tmp_path/"solution.asol").write_bytes(b"unexpected changed solution")
    hfss.fields.ExportOnGrid = change_retained_evidence
    with pytest.raises(exports.FieldExportFailure, match="hash or size differs"):
        exports.export_unit_basis_fields(hfss, source, req, output_root=tmp_path/"exports", solve_evidence=evidence, backend=load_backend())
    assert not (tmp_path/"exports/export-report.yaml").exists()


def test_original_request_requires_explicit_read_compatibility_and_never_changes_fresh_identity(source):
    backend = load_backend()
    current = request(source)
    original = dict(current, schema=exports.LEGACY_REQUEST_SCHEMA,
                    source_simir_sha256=exports._legacy_digest(source))
    original.pop("encoding")
    with pytest.raises(ValueError, match="bound"):
        exports.plan_exports(source, original, backend=backend)
    admitted = exports.plan_exports(source, original, backend=backend, allow_legacy_request=True)
    assert admitted["schema"] == exports.REQUEST_SCHEMA
    assert admitted["encoding"] == native_data.ENCODING
    assert admitted["request_binding_encoding"] == "legacy-json-v1"
    assert admitted["source_simir_sha256"] == exports._digest(source)
    assert original["schema"] == exports.LEGACY_REQUEST_SCHEMA


def test_fresh_request_rejects_wrong_encoding_even_when_identity_matches(source):
    current = request(source)
    current["encoding"] = "legacy-json-v1"
    with pytest.raises(ValueError, match="bound"):
        exports.plan_exports(source, current, backend=load_backend(), allow_legacy_request=True)
