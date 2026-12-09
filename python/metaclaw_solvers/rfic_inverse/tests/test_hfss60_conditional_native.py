"""Fake-only controls for conditional owned lifecycle; never native evidence."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse import hfss60_conditional_native as subject
from metaclaw_solvers.rfic_inverse import hfss60_native as native
from metaclaw_solvers.rfic_inverse.hfss60_watchdog import default_policy
from metaclaw_solvers.rfic_inverse.tests.test_hfss60_conditional import lowered, region_lowered, source, compiled


def controls():
    now = datetime.now(timezone.utc)
    return dict(schema=subject.SCHEMA, purpose=subject.PURPOSE, operation='cad_pilot',
        budget=dict(wall_seconds=3600, issued_at_utc=now.isoformat(),
            deadline_utc=(now+timedelta(seconds=3600)).isoformat(),
            maximum_export_bytes=64*2**20, external_supervisor_required=True),
        resource_watchdog=default_policy())


@pytest.fixture(scope='module')
def native_input(lowered):
    return native.build_native_request(lowered, controls=controls(), resource_policy={'policy_id':'test_only_no_execution'})


def test_conditional_native_source_reconstructs_with_closed_diagnostic_purpose(native_input):
    value = native.validate_input(native_input, require_native=True)
    assert native.validate_input(native_input, require_native=True, reconstruct=False) == value
    assert value['execution']['purpose'] == 'conditional_diagnostic'
    assert value['execution']['operation'] == 'cad_pilot'
    assert not native_input['metadata']['rfic60_conditional']['physical_qualification']
    assert 'hfss/metaclaw_solvers/rfic_inverse/hfss60_conditional_native.py' in native.bound_support()
    names = [e['id']+':1' for e in native_input['excitations']]
    roster = [v for n in names for v in (n, 'Lumped Port')]
    assert native.bind_sources(native_input, roster)['native_source_order'] == names


def test_managed_host_explicitly_captures_conditional_compiler_import_graph():
    import ast
    from pathlib import Path
    from metaclaw_hfss.runtime import design_host
    root = Path(__file__).resolve().parents[4]
    captured = set(design_host._RFIC60_SOURCE_FILES) | set(design_host._ASSETS)
    # Check the source compiler's import graph, independent of other tests that
    # may already have loaded unrelated RFIC solvers in this interpreter.
    pending = ['metaclaw_solvers.rfic_inverse.'+name for name in
               ('hfss60_conditional','hfss60_conditional_native','family60')]
    visited = set()
    while pending:
        name = pending.pop()
        if name in visited: continue
        visited.add(name)
        path = root/'python'/Path(*name.split('.')).with_suffix('.py')
        if not path.is_file(): path = root/'python'/Path(*name.split('.'))/'__init__.py'
        assert path.relative_to(root).as_posix() in captured
        for item in ast.parse(path.read_text(encoding='utf-8')).body:
            if isinstance(item, ast.Import):
                pending.extend(alias.name for alias in item.names if alias.name.startswith('metaclaw_solvers.'))
            elif isinstance(item, ast.ImportFrom):
                package = name.split('.')[:-item.level] if item.level else []
                target = '.'.join(package+([item.module] if item.module else []))
                if item.module and target.startswith('metaclaw_solvers.'):
                    pending.append(target)
                elif item.level and not item.module:
                    pending.extend(target+'.'+alias.name for alias in item.names)


@pytest.mark.parametrize('defect', ['purpose','extra','infinite_wall','ceiling','timestamp','supervision','output','watchdog'])
def test_diagnostic_allocation_cannot_widen(native_input, defect):
    value = controls()
    if defect == 'purpose': value['purpose'] = 'qualification'
    elif defect == 'extra': value['allow_launch'] = True
    elif defect == 'infinite_wall': value['budget']['wall_seconds'] = float('inf')
    elif defect == 'ceiling': value['budget']['wall_seconds'] = 3601
    elif defect == 'timestamp': value['budget']['issued_at_utc'] = value['budget']['deadline_utc']
    elif defect == 'supervision': value['budget']['external_supervisor_required'] = False
    elif defect == 'output': value['budget']['maximum_export_bytes'] += 1
    else: value['resource_watchdog']['maximum_owned_rss_bytes'] += 1
    with pytest.raises(ValueError): subject.validate_controls(value, native_input)


def test_pilot_stops_before_analyze_and_preserves_failed_solver_status(native_input, tmp_path, monkeypatch):
    from metaclaw_solvers.rfic_inverse import hfss60_watchdog
    monkeypatch.setattr(hfss60_watchdog, 'pre_analyze', lambda *a, **kw: {'synthetic':True})
    (tmp_path/'evidence').mkdir()
    args = SimpleNamespace(checkpoint_dir=tmp_path/'checkpoints')
    assert native.checkpoint(native_input, args, 'before_construction')['remaining_seconds'] > 0
    with pytest.raises(RuntimeError, match='completed before Analyze'):
        native.checkpoint(native_input, args, 'before_solve')
    receipt = json.loads((tmp_path/'evidence/conditional-cad-pilot-complete.json').read_text())
    assert receipt['owned_cleanup_pending'] and receipt['construction_and_independent_reopen_reached']
    assert not receipt['native_analyze_started'] and not receipt['actual_mesh_generated']
    assert not receipt['physical_qualification'] and not receipt['production_admission']


def test_worker_fails_changed_contact_before_native(native_input):
    bad = deepcopy(native_input)
    bad['metadata']['rfic60_conditional']['cap_manifest'][0]['corners_um'][0][0] += .01
    with pytest.raises(ValueError, match='cap physical source binding'):
        subject.validate_input(bad, reconstruct=False)


def cap_fixture(tmp_path, *, defect=None):
    # Rectangle intentionally has tied coordinates; native tolerance jitter
    # reverses lexicographic sorting without changing its physical shape.
    wanted = np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    points = wanted.copy()
    if defect == 'jitter': points[[0,3],0] = [1e-8,-1e-8]
    if defect == 'moved_vertex': points[0,0] += 1e-5
    cap = dict(contact_id='contact', boundary_id='PEC_contact', node_id='cap', corners_um=wanted.tolist())
    simir = dict(boundaries=[dict(id='PEC_contact',kind='pec')], excitations=[],
        metadata={'rfic60_conditional': {'cap_manifest':[cap]}})
    assignments = [10] if defect != 'wrong_assignment' else [99]
    if defect == 'duplicate_assignment': assignments = [10,10]
    edges = [(0,1),(1,2),(2,3),(3,0)]
    if defect == 'diagonal': edges[3] = (3,1)
    editor = SimpleNamespace(GetModelUnits=lambda:'um', GetObjectsInGroup=lambda group:['sheet'],
        GetFaceIDs=lambda name:[20], GetObjectIDByName=lambda name:10,
        GetVertexIDsFromObject=lambda name:[0,1,2,3], GetVertexPosition=lambda i:points[i],
        GetEdgeIDsFromFace=lambda face:[0,1,2,3], GetVertexIDsFromEdge=lambda edge:list(edges[edge]),
        GetEdgeLength=lambda edge:float(np.linalg.norm(points[edges[edge][1]]-points[edges[edge][0]])),
        GetFaceArea=lambda face:1.)
    registry = ['PEC_contact','Perfect E']
    if defect == 'extra_boundary': registry += ['unbound','Perfect E']
    module = SimpleNamespace(GetBoundaries=lambda:registry, GetBoundaryAssignment=lambda name:assignments)
    text = "$begin 'PEC_contact'\nBoundType='Perfect E'\nInfGroundPlane="+('true' if defect == 'ground' else 'false')+"\n$end 'PEC_contact'\n$end 'AnsoftProject'"
    (tmp_path/'project.aedt').write_text(text)
    hfss = SimpleNamespace(odesign=SimpleNamespace(SetActiveEditor=lambda name:editor, GetModule=lambda name:module),
        oproject=SimpleNamespace(GetPath=lambda:str(tmp_path),GetName=lambda:'project'))
    return hfss, simir


@pytest.mark.parametrize('defect', [None,'jitter'])
def test_independent_finite_cap_readback_uses_unique_corner_correspondence(tmp_path, defect):
    hfss, simir = cap_fixture(tmp_path, defect=defect)
    result = subject.verify_caps(hfss,simir,node_object_map={'cap':['sheet']})
    assert result['passed'] and result['cap_count'] == 1
    assert not result['physical_reference_qualified'] and not result['wrapper_cache_used_as_evidence']


@pytest.mark.parametrize('defect', ['moved_vertex','wrong_assignment','duplicate_assignment','diagonal','extra_boundary','ground'])
def test_independent_cap_readback_refuses_unbound_geometry_or_ground(tmp_path, defect):
    hfss, simir = cap_fixture(tmp_path, defect=defect)
    with pytest.raises(ValueError): subject.verify_caps(hfss,simir,node_object_map={'cap':['sheet']})


def test_cad_pilot_cannot_export_rf(native_input, tmp_path):
    with pytest.raises(ValueError, match='CAD pilot cannot export'):
        subject.export_network(None,native_input,report={},output_dir=tmp_path,args=None,backend=None)


def test_closed_region_policy_survives_exact_host_and_worker_native_reconstruction(region_lowered):
    simir=native.build_native_request(region_lowered,controls=controls(),resource_policy={'policy_id':'test_only_no_execution'})
    source=native.validate_input(simir,require_native=True)
    assert native.validate_input(simir,require_native=True,reconstruct=False)==source
    assert source['lowering_options']['mesh_policy']==region_lowered['lowering_options']['mesh_policy']
    assert not simir['metadata']['rfic60_conditional']['physical_qualification']
