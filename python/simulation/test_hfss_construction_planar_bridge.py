"""Source selection and fresh-reopen integration gates; no Desktop calls."""
import copy
import hashlib
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import planar_bridge
from simulation.test_hfss_construction_planar_step import source


@pytest.fixture
def case(tmp_path):
    raw = source()
    path = tmp_path / "sheet.step"
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    document = {"units": {"length": "mm"}, "frames": [], "relations": [], "nodes": [
        {"id": "sheet", "geometry": {"kind": "imported_asset", "asset": {"format": "step", "path": "sheet.step"},
         "asset_sha256": digest, "asset_byte_count": len(raw), "expected_imported_object_count": 1,
         "expected_imported_object_types": ["sheet"]}}]}
    backend = SimpleNamespace(frame_transform_operations=lambda *args: [])
    return document, tmp_path, {"sheet": digest}, backend


def prepare(case):
    document, directory, selection, backend = case
    return planar_bridge.prepare_nodes(document, directory, selection, backend=backend)


def test_exact_source_selection_preserves_input_and_hole_geometry(case):
    before = copy.deepcopy(case[0])
    result = prepare(case)
    assert case[0] == before
    assert result["sheet"]["plan"]["area_model_decimal"] == "12"
    assert result["sheet"]["plan"]["hole_count"] == 0
    assert result["sheet"]["external_transforms"] == []


def test_default_requires_no_assets_or_native_backend(tmp_path):
    assert planar_bridge.prepare_nodes({}, tmp_path, None, backend=None) == {}


@pytest.mark.parametrize("mutation,match", [
    (lambda d: d["nodes"][0]["geometry"].update(asset_sha256="0"*64), "hash contract"),
    (lambda d: d["nodes"][0]["geometry"].update(asset_byte_count=1), "size differs"),
    (lambda d: d["nodes"][0]["geometry"].update(expected_imported_object_types=["solid"]), "single-sheet"),
    (lambda d: d["nodes"][0]["geometry"].update(expected_imported_object_count=2), "single-sheet"),
    (lambda d: d["nodes"][0]["geometry"]["asset"].update(import_transform={"translation": [0,0,1]}), "identity"),
    (lambda d: d["nodes"][0]["geometry"]["asset"].update(import_transform={"scale": [2,2,2]}), "identity"),
    (lambda d: d.update(relations=[{"kind": "boolean_subtract", "source": "tool", "target": "sheet"}]), "Boolean"),
])
def test_unsupported_source_changes_are_rejected_before_native_work(case, mutation, match):
    mutation(case[0])
    with pytest.raises(ValueError, match=match):
        prepare(case)


def test_unknown_node_and_malformed_hash_are_rejected(case):
    case[2]["unknown"] = "0"*64
    with pytest.raises(ValueError, match="missing or ambiguous"):
        prepare(case)
    case[2].pop("unknown")
    case[2]["sheet"] = True
    with pytest.raises(ValueError, match="SHA-256"):
        prepare(case)


def test_source_file_mutation_rejected(case):
    path = case[1] / "sheet.step"
    raw = path.read_bytes()
    path.write_bytes(raw.replace(b"4,0,0", b"5,0,0", 1))
    with pytest.raises(ValueError, match="source hash"):
        prepare(case)


def test_external_frame_operation_is_not_silently_ignored(case):
    case[3].frame_transform_operations = lambda *args: [{"operation": "rotate", "angle": 90}]
    with pytest.raises(ValueError, match="identity"):
        prepare(case)


def test_reopen_without_selected_geometry_needs_no_native_calls():
    result = planar_bridge.verify_reopened(None, [{"node_id": "box"}])
    assert result["selected_count"] == 0


def test_reopen_rejects_unrecognized_alternate_evidence():
    with pytest.raises(RuntimeError, match="Unexpected alternate"):
        planar_bridge.verify_reopened(None, [{"import_registration": {"alternate_construction": {"verified": True}}}])


def test_contractions_are_explicit_and_cannot_increase_source_budget(case):
    document, directory, selection, backend = case
    before = copy.deepcopy(document)
    strict = prepare(case)["sheet"]
    assert planar_bridge._allow_contractions(strict) is False
    bounded = planar_bridge.prepare_nodes(document, directory, selection, backend=backend,
        contraction_nodes=["sheet"])["sheet"]
    assert planar_bridge._allow_contractions(bounded) is True
    assert bounded["plan"] == strict["plan"]
    assert document == before
    for key, value in [("position_budget_model_decimal", "1"), ("source_asset_sha256", "0"*64),
                       ("allow_source_uncertainty_contractions", 1), ("unknown", True)]:
        changed = copy.deepcopy(bounded)
        changed["readback_policy"][key] = value
        with pytest.raises(ValueError, match="source-bound geometry budget"):
            planar_bridge._allow_contractions(changed)


@pytest.mark.parametrize("selection", [True, "sheet", ["sheet", "sheet"], [1], ["unknown"]])
def test_contraction_selection_rejects_unbound_or_ambiguous_nodes(case, selection):
    document, directory, nodes, backend = case
    with pytest.raises(ValueError):
        planar_bridge.prepare_nodes(document, directory, nodes, backend=backend, contraction_nodes=selection)


def test_contractions_cannot_bypass_default_disabled_planar_route(tmp_path):
    with pytest.raises(ValueError):
        planar_bridge.prepare_nodes({}, tmp_path, None, backend=None, contraction_nodes=["sheet"])


def diagnostic_modeler(fault=None):
    from pathlib import Path
    calls=[];state={'exported':False}
    def names(group):
        if group!='Sheets':return []
        if fault=='missing':return []
        return ['sheet','unrelated'] if state['exported'] and fault=='inventory' else ['sheet']
    def export(name,folder,extension,**options):
        calls.append((name,folder,extension,options));state['exported']=True
        if fault=='raise':raise RuntimeError('transport export failure')
        if fault=='return':return False
        content=b'not STEP' if fault=='header' else b'ISO-10303-21;\nEND-ISO-10303-21;'
        if fault=='large':content+=b' '* (2*1024*1024)
        if fault!='absent':(Path(folder)/(name+extension)).write_bytes(content)
        return True
    return SimpleNamespace(oeditor=SimpleNamespace(GetObjectsInGroup=names),export_3d_model=export),calls


def test_rejected_step_export_is_named_unverified_and_never_overwrites(tmp_path):
    modeler,calls=diagnostic_modeler();hfss=SimpleNamespace(modeler=modeler)
    result=planar_bridge.capture_rejected_sheet(hfss,'sheet',tmp_path)
    assert result['status']=='captured_unverified' and result['verified'] is False
    assert result['geometry_acceptance_granted'] is False and result['project_saved'] is False
    assert calls[0][3]=={'assignment_to_export':['sheet']}
    old=(tmp_path/'rejected-planar/sheet/native.step').read_bytes()
    second=planar_bridge.capture_rejected_sheet(hfss,'sheet',tmp_path)
    assert second['status']=='failed' and len(calls)==1
    assert (tmp_path/'rejected-planar/sheet/native.step').read_bytes()==old


@pytest.mark.parametrize('fault',['missing','raise','return','header','large','absent','inventory'])
def test_secondary_export_failures_never_grant_acceptance(tmp_path,fault):
    modeler,_=diagnostic_modeler(fault)
    result=planar_bridge.capture_rejected_sheet(SimpleNamespace(modeler=modeler),'sheet',tmp_path)
    assert result['status']=='failed' and result['verified'] is False
    assert result['geometry_acceptance_granted'] is False and 'error' in result


@pytest.mark.parametrize('reason', ['bounds_mismatch', 'edge_count_mismatch'])
def test_export_preserves_primary_bounds_failure(case,monkeypatch,reason):
    from simulation.adapters.hfss_construction import planar_native
    binding=prepare(case)['sheet'];backend=SimpleNamespace(safe_name=lambda x:x)
    failure=planar_native.PlanarGeometryMismatch('original bounds failure',{'reason':reason})
    def reject(*args,**kwargs):raise failure
    monkeypatch.setattr(planar_native,'create_sheet',reject)
    modeler,_=diagnostic_modeler('raise')
    importer=planar_bridge.make_importer(binding,backend=backend,output_dir=case[1])
    with pytest.raises(planar_native.PlanarGeometryMismatch) as caught:
        importer(SimpleNamespace(modeler=modeler),case[0]['nodes'][0],case[1]/'sheet.step',{})
    assert caught.value is failure and str(caught.value)=='original bounds failure'
    assert failure.native_geometry_diagnostic['rejected_native_step']['status']=='failed'
