"""Original Modal04 saved v242 boundary schema, through pinned PyAEDT parser.

Fixture is the unchanged BoundarySetup/AssignedEntities text from Modal04's
68,110-byte CanonicalDesign.aedt (2026-09-26); no model or physics edit. The
synthetic outer envelope only removes unrelated project/session metadata.
"""
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
import os
import re
import pytest
from metaclaw_core.aedt_edit.modal_sources import saved_wave_semantics,SAVED_LINE_ROUNDOFF_M
from metaclaw_solvers.rfic_inverse import hfss60_modal_native as native,hfss60_modal_calibration as model
from simulation.adapters.hfss_construction import modal_calibration_ports as ports

FIXTURE=Path(__file__).parent/'fixtures/modal04-saved-wave-ports.aedt'


def retained(path=FIXTURE):
    from ansys.aedt.core.internal.load_aedt_file import load_keyword_in_aedt_file
    from ansys.aedt.core.modules.boundary.common import BoundaryObject
    parsed=load_keyword_in_aedt_file(path,'HFSSModel')['HFSSModel']
    app=SimpleNamespace(design_properties=parsed,odesign=object(),design_type='HFSS',get_oo_name=lambda *args:[])
    raw={name:ports.property_snapshot(BoundaryObject(app,name,boundarytype='Wave Port').props) for name in ('L','R')}
    text=path.read_text();bindings={}
    for name in ('L','R'):
        object_id=raw[name]['Objects'][0];edges={};faces=set()
        for block in re.findall(r"\$begin 'AssignedEdge'.*?\$end 'AssignedEdge'",text,re.S):
            if int(re.search(r'ParentObjectID=(\d+)',block)[1])!=object_id:continue
            edge=int(re.search(r'kID=(\d+)',block)[1]);faces.add(int(re.search(r'ParentFaces\[1: (\d+)\]',block)[1]))
            rows=re.findall(r'TolVt\(([^)]+)\)',block)
            edges[str(edge)]={'vertices_mm':[[float(x) for x in row.split(',')[:3]] for row in rows]}
        bindings[name]={'object_id':object_id,'object_name':'wave_'+name,'face_ids':sorted(faces),'edges':edges}
    return parsed,raw,bindings


@pytest.mark.parametrize('name',['L','R'])
def test_actual_saved_boundary_old_equality_fails_new_semantics_pass(name):
    parsed,raw,bindings=retained();expected=model.expected_wave_properties(name)
    assert not ports.properties_equal(raw[name],expected)
    result=saved_wave_semantics(raw[name],expected,bindings[name],model_units='mm')
    assert result['verified'] and result['normalized_properties']==expected
    assert 0<float(SAVED_LINE_ROUNDOFF_M)<3e-17
    assert result['native_nonphysical_metadata']['ID']==(4 if name=='L' else 5)
    original=os.environ.get('MODAL04_ORIGINAL_PROJECT')
    if original:
        _,full_raw,full_bindings=retained(Path(original))
        assert full_raw==raw and full_bindings==bindings


@pytest.mark.parametrize('kind',['shift','reverse','mode_swap','foreign_edge','foreign_object','renorm',
    'deembed','extra_setting','missing_mode','unknown_unit','bad_edge','not_midpoint','nonfinite','bool_id'])
def test_saved_native_physical_or_ambiguous_changes_refused(kind):
    _,raw,bindings=retained();r=raw['L'];b=bindings['L'];units='mm'
    p=r['Modes']['Mode1']['IntLine']['GeometryPosition']
    if kind=='shift':p[0]['ZPosition']='1e-12'
    elif kind=='reverse':p.reverse()
    elif kind=='mode_swap':r['Modes']['Mode1']['IntLine'],r['Modes']['Mode2']['IntLine']=r['Modes']['Mode2']['IntLine'],r['Modes']['Mode1']['IntLine']
    elif kind=='foreign_edge':p[0]['EntityID']=999
    elif kind=='foreign_object':r['Objects']=[100]
    elif kind=='renorm':r['Modes']['Mode1']['RenormImp']='50ohm'
    elif kind=='deembed':r['DeembedDist']='1mm'
    elif kind=='extra_setting':r['UnknownPhysicalSetting']=True
    elif kind=='missing_mode':del r['Modes']['Mode2']
    elif kind=='unknown_unit':units='um'
    elif kind=='bad_edge':b['edges']['88']['vertices_mm'][0][0]=-2.
    elif kind=='not_midpoint':b['edges']['88']['vertices_mm'][1][1]=2.
    elif kind=='nonfinite':p[0]['XPosition']='NaN'
    elif kind=='bool_id':r['ID']=True
    with pytest.raises(ValueError):saved_wave_semantics(r,model.expected_wave_properties('L'),b,model_units=units)


def test_actual_saved_wrapper_through_complete_reopen_consumer(tmp_path):
    parsed,raw,bindings=retained();objects={}
    for side,b in bindings.items():
        edges=[SimpleNamespace(id=int(e),vertices=[SimpleNamespace(position=v) for v in data['vertices_mm']]) for e,data in b['edges'].items()]
        objects['wave_'+side]=SimpleNamespace(id=b['object_id'],name=b['object_name'],edges=edges,faces=[SimpleNamespace(id=f) for f in b['face_ids']])
    class Modeler(dict):model_units='mm'
    app=SimpleNamespace(modeler=Modeler(objects),boundaries=[SimpleNamespace(name=s,props=raw[s]) for s in raw],
        project_file=str(tmp_path/'saved.aedt'),oboundary=SimpleNamespace(
            GetExcitations=lambda:[x for s in model.fixture('A')['source_order'] for x in (s,'Wave Port')],
            GetBoundaryAssignment=lambda side:bindings[side]['face_ids']))
    Path(app.project_file).write_bytes(FIXTURE.read_bytes())
    issued=datetime(2026,9,26,tzinfo=timezone.utc)
    request=native.build_request('A',created_at=issued.isoformat(),controls=native.minimal_controls(issued),resource_policy=native.resource_binding())
    result=native.read_ports(app,request)
    assert result['verified'] and result['raw_saved_port_properties']==raw
    assert result['saved_port_properties']=={s:model.expected_wave_properties(s) for s in ('L','R')}
    assert (tmp_path/'modal-port-readback-01.yaml').is_file()
    raw['L']['Modes']['Mode1']['IntLine']['GeometryPosition'][0]['ZPosition']='.001'
    with pytest.raises(ValueError,match='physical integration endpoint'):native.read_ports(app,request)
    assert '.001' in (tmp_path/'modal-port-readback-02.yaml').read_text()
    assert '.001' not in (tmp_path/'modal-port-readback-01.yaml').read_text()


@pytest.mark.parametrize('corrupt',[None,'native_raw','binding_object','binding_face','normalized','metadata'])
def test_offline_receipt_replays_raw_semantics_and_independent_geometry(corrupt):
    from metaclaw_solvers.rfic_inverse import hfss60_modal_receipts as reader
    from metaclaw_solvers.rfic_inverse.tests.test_hfss60_modal_receipts import geometry_fixture,add_ports
    _,report=geometry_fixture();objects=add_ports(report,'A',{})
    _,raw,bindings=retained();port=report['native_reopen']['rfic60_port_geometry']
    del port['source_state']
    port.update(postprocessing_source_gate='deferred_until_after_native_network_export',
        raw_saved_port_properties=raw,saved_port_bindings=bindings,saved_model_units='mm',
        saved_port_semantics={s:saved_wave_semantics(raw[s],model.expected_wave_properties(s),bindings[s],model_units='mm') for s in raw})
    for side,binding in bindings.items():
        target='wave_'+side;objects[target]['face_ids']=binding['face_ids'][:]
        port['native_assignments'][side]=binding['face_ids'][:]
        row=next(m for m in report['construction']['native_mesh_readback']['operations'] if m['assignment_names']==[target])
        row['native_assignment_id_tokens']=[str(binding['object_id'])]
    if corrupt=='native_raw':raw['L']['Modes']['Mode2']['CharImp']='Zpi'
    elif corrupt=='binding_object':bindings['L']['object_id']=999;raw['L']['Objects']=[999]
    elif corrupt=='binding_face':bindings['L']['face_ids']=[999]
    elif corrupt=='normalized':port['saved_port_properties']['L']['NumModes']=1
    elif corrupt=='metadata':port['saved_port_semantics']['L']['native_nonphysical_metadata']['ID']=999
    if corrupt is None:assert reader.ports_and_boundaries(report,'A',objects)
    else:
        with pytest.raises(ValueError):reader.ports_and_boundaries(report,'A',objects)
