"""Synthetic parsed-native seams; no corpus files, native process or solve."""
import copy
from decimal import Decimal
import hashlib
import json

import pytest

from simulation.adapters.hfss_construction import saved_observation_protocol as protocol
from simulation.adapters.hfss_construction import saved_cylinder, saved_plane_wave, saved_port_contact
from simulation.test_hfss_construction_saved_cylinder import fixture as cylinder_fixture


def node(name, assignments=None, children=None, calls=None):
    return {'name':name, 'assignments':assignments or {}, 'children':children or [], 'calls':calls or []}


def world():
    return {'id':'world','parent':None,'transform':{'translation':[0,0,0], 'scale':[1,1,1],
            'rotation':{'kind':'euler_xyz','value':[0,0,0]}}}


def check_result(report, source):
    assert report['schema'] in protocol.SCHEMAS
    assert report['encoding'] == report['source_binding_encoding'] == protocol.data_protocol.ENCODING
    assert report['source_simir_sha256'] == protocol.data_protocol.canonical_sha256(source)
    assert protocol.data_protocol.loads(protocol.data_protocol.dumps(report)) == report
    assert report['native_calls'] is False and report['training_admitted'] is False


def test_cylinder_full_report_binds_typed_source_without_touching_geometry(monkeypatch):
    part, cylinder, source, initial = cylinder_fixture()
    source['nodes'] = [cylinder]
    before = copy.deepcopy(source)
    monkeypatch.setattr(saved_cylinder, '_model_tree', lambda *args:node('HFSSModel',children=[part]))
    raw = b'synthetic-cylinder-parser-seam'
    report = saved_cylinder.verify_saved_cylinders(raw, expected_sha256=hashlib.sha256(raw).hexdigest(),
        design_name='Model',simir=source,initial_readbacks=[initial],node_ids=['hole'])
    check_result(report, source)
    assert report['checks'][0]['saved_initial_cylinder_verified'] and source == before


def test_plane_wave_full_report_binds_source_and_keeps_scope(monkeypatch):
    source={'units':{'length':'mm'},'frames':[world()], 'excitations':[{'id':'wave','kind':'plane_wave',
        'frame':'world','polarization':'linear_y','waveform':{'propagation_vector':[0,0,1]}}]}
    properties={'ID':'1','BoundType':'Plane Incident Wave','IsCartesian':'true','IsPropagating':'true',
        'IsEvanescent':'false','IsEllipticallyPolarized':'false', 'EoX':'0','EoY':'1','EoZ':'0',
        'kX':'0','kY':'0','kZ':'1','OriginX':'0mm','OriginY':'0mm','OriginZ':'0mm'}
    tree=node('HFSSModel',children=[node('ModelSetup',children=[node('GeometryCore',{'Units':'mm'})]),
        node('BoundarySetup',children=[node('Boundaries',children=[node('wave',properties)])]),
        node('Solutions',{'UseSpecifiedIncidentPower':'false','FieldType':'ScatteredFields'},calls=[{
            'name':'SourceEntry','raw':"ID=1,Index=0,Terminal=false,Terminated=false,Magnitude='1',Phase='0deg'"}])])
    monkeypatch.setattr(saved_plane_wave,'_model_tree',lambda *args:tree)
    fresh={'name':'Model','type':'HFSS','units':'mm','excitations':['wave','Plane Incident Wave']}
    raw=b'synthetic-wave-parser-seam'
    report=saved_plane_wave.verify_saved_plane_wave(raw,expected_sha256=hashlib.sha256(raw).hexdigest(),
        design_name='Model',simir=source,fresh_design=fresh)
    check_result(report,source)
    assert report['native_unit_source_verified'] and not report['frequency_setup_verified']
    properties['kZ']='-1'
    with pytest.raises(ValueError,match='polarization or propagation'):
        saved_plane_wave.verify_saved_plane_wave(raw,expected_sha256=hashlib.sha256(raw).hexdigest(),
            design_name='Model',simir=source,fresh_design=fresh)


def test_contact_full_report_binds_source_and_preserves_line_order(monkeypatch):
    source={'units':{'length':'mm'},'frames':[world()], 'nodes':[{'id':name} for name in ('sheet','signal','reference')],
        'excitations':[{'id':'port','kind':'wave_port','frame':'world','target_node':'sheet',
            'waveform':{'modes':1,'signal_node':'signal','reference_node':'reference',
                        'integration_line':{'start':[0,0,0],'end':[1,0,0]}}}]}
    owners={'sheet':{'body_id':1,'kind':'plane','bounds':[[0,-.5,0],[1,.5,0]]},
            'signal':{'body_id':2,'kind':'box','bounds':[[-1,-1,-1],[0,1,1]]},
            'reference':{'body_id':3,'kind':'box','bounds':[[1,-1,-1],[2,1,1]]}}
    for owner in owners.values():
        owner['bounds'] = [Decimal(str(value)) for point in owner['bounds'] for value in point]
    positions=[node('GeometryPosition',{'EntityID':str(i)}) for i in (7,8)]
    boundary=node('port',{'BoundType':'Wave Port','NumModes':'1'},[
        node('Modes',children=[node('Mode',{'UseIntLine':'true'},[node('IntLine',children=positions)])])],
        [{'name':'Objects','raw':'1'}])
    parts=[node('GeometryPart',children=[node('Attributes',{'Name':name})]) for name in owners]
    edges=[node('AssignedEdge',{'kID':str(i)},[node('EdgeData',{'ParentObjectID':str(body)})]) for i,body in [(7,2),(8,3)]]
    tree=node('HFSSModel',children=[node('ModelSetup',children=[node('GeometryCore',{'Units':'mm'})]),boundary,*parts,*edges])
    monkeypatch.setattr(saved_port_contact,'_model_tree',lambda *args:tree)
    monkeypatch.setattr(saved_port_contact,'_primitive',lambda part,source,*args:owners[source['id']])
    monkeypatch.setattr(saved_port_contact,'_edge_center',lambda position,*args:[0,0,0] if position['assignments']['EntityID']=='7' else [1,0,0])
    fresh={'name':'Model','type':'HFSS','units':'mm','objects':{name:{} for name in owners}}
    raw=b'synthetic-contact-parser-and-primitive-seam'
    report=saved_port_contact.verify_wave_port_edge_centers(raw,expected_sha256=hashlib.sha256(raw).hexdigest(),
        design_name='Model',simir=source,excitation_id='port',fresh_design=fresh)
    check_result(report,source)
    assert [row['contact_role'] for row in report['checks']]==['signal','reference']
    assert report['geometric_contacts_verified'] and not report['electrical_mode_verified']


@pytest.mark.parametrize('schema',list(protocol.SCHEMAS.values()))
def test_original_identity_inspection_cannot_be_current_authority(schema):
    source={'exact_integer':2**60+1,'length':3.0,'label':'original α'};raw=b'original-native-proof'
    report={'schema':schema,'source_simir_sha256':hashlib.sha256(json.dumps(source,sort_keys=True,
        separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest(),
        'output_sha256':hashlib.sha256(raw).hexdigest()}
    before=copy.deepcopy(report)
    result=protocol.inspect_original_identity(report,simir=source,saved_bytes=raw)
    assert result['original_identity_verified'] and not result['semantic_requalification_performed']
    assert not result['current_authorization_granted'] and report==before
    with pytest.raises(ValueError,match='binding differs'):
        protocol.inspect_original_identity(report,simir=source,saved_bytes=raw+b'changed')
    report['encoding']=protocol.data_protocol.ENCODING
    with pytest.raises(ValueError,match='Explicit original'):
        protocol.inspect_original_identity(report,simir=source,saved_bytes=raw)
