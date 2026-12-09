"""Exact blocked request retention, with fake native APIs and saved text only."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import model_preparation_draft_metadata as metadata
from simulation.test_hfss_model_preparation_contract import periodic,compile_spec,contract


def canonical_and_mapping(lx=15.800000000000004):
    spec=periodic();ly=lx*3**.5
    spec['study'].update(minimum_passes=2,minimum_converged_passes=2,maximum_passes=12,
                         additional_adaptive_verification_frequencies_ghz=[77,85])
    spec['geometry'].update(lx_mm=lx,ly_mm=ly,rectangular_vectors_mm=[[lx,0,0],[0,ly,0]],
                            bounds_mm=[[-lx/2,-ly/2,-.5],[lx/2,ly/2,.5]])
    spec['modes_per_port']=contract.expected_mode_roster(lx,ly)
    spec['retained_mode_count_per_port']=len(spec['modes_per_port'])
    canonical=compile_spec(spec)
    mapping={'assets':[{'asset_id':row['asset_id'],'object_names':['ScreenA','ScreenB','ScreenC']}
                       for row in canonical['geometry_assets']]}
    return canonical,mapping


def project(path,notes,*,name='Model',extra='',binary=b''):
    path.write_bytes(("$begin 'AnsoftProject'\n$begin 'HFSSModel'\nName='"+name+"'\nNotes=$begin_cdata$"+notes+
                      "$end_cdata$\n"+extra+"$end 'HFSSModel'\n$end 'AnsoftProject'\n").encode('utf8')+binary)


def fake_native(path,*,boundaries=(),excitations=(),setups=()):
    calls=[]
    boundary=SimpleNamespace(GetBoundaries=lambda:list(boundaries),GetExcitations=lambda:list(excitations))
    analysis=SimpleNamespace(GetSetups=lambda:list(setups))
    design=SimpleNamespace(GetName=lambda:'HFSS;Model',EditNotes=lambda notes:calls.append(notes),
                           GetModule=lambda name:{'BoundarySetup':boundary,'AnalysisSetup':analysis}[name])
    return SimpleNamespace(odesign=design,oproject=SimpleNamespace(GetPath=lambda:str(path.parent),GetName=lambda:path.stem)),calls


def test_complete_650_per_port_exact_canonical_and_all_definition_plans():
    canonical,mapping=canonical_and_mapping();before=deepcopy(canonical)
    request=metadata.blocked_draft_request(canonical,mapping);notes=metadata.encode_blocked_draft_notes(request)
    assert request['requested_mode_count_per_port']==650
    for port in ('P1','P2'):
        assert len(request['requested_mode_rosters'][port])==650
        assert [row['native_mode_index'] for row in request['requested_mode_rosters'][port]]==list(range(1,651))
    assert request['exact_canonical_request']==canonical==before
    assert set(request['requested_definition_plan'])>={'setup_properties','sweep_properties','mesh_ladder_mm','output_plan',
                                                    'report_definitions','field_definitions','physical_output_definitions'}
    assert len(request['requested_definition_plan']['output_plan']['columns'])==4
    assert len(notes.encode('utf8'))<metadata.MAX_NOTES_BYTES
    assert '650: m ' in notes
    assert all(request[key] is False for key in ('setup_ready','native_mode_roster_assigned','native_ports_created',
                                                'native_setup_definitions_created','analyze_authorized','qualified'))


@pytest.mark.parametrize('lx,count',[(6.500000000000001,114),(8.400000000000002,182),(12.1,374),(15.800000000000004,650)])
def test_every_blocked_size_preserves_both_complete_rosters(lx,count):
    canonical,mapping=canonical_and_mapping(lx);request=metadata.blocked_draft_request(canonical,mapping)
    assert request['requested_mode_count_per_port']==count
    assert request['requested_mode_rosters']['P1']==request['requested_mode_rosters']['P2']
    assert len(request['requested_mode_rosters']['P1'])==count
    assert metadata.encode_blocked_draft_notes(request).count('polarization ')==count


def test_saved_multiline_notes_bound_to_fresh_path_design_and_empty_registry(tmp_path):
    canonical,mapping=canonical_and_mapping();path=tmp_path/'model.aedt';native,calls=fake_native(path)
    result=metadata.write_blocked_draft_metadata(native,canonical,mapping)
    assert result['saved_reopened_verified'] is False and len(calls)==1
    project(path,calls[0],binary=b'\xff\xfeNotes=garbage')
    readback=metadata.verify_blocked_draft_metadata(native,canonical,mapping,project_path=path)
    assert readback['verified'] and readback['complete_requested_mode_rosters_verified']
    assert readback['setup_ready'] is False and readback['native_mode_roster_assigned'] is False


@pytest.mark.parametrize('change',['payload','source','wrong_path','wrong_design','boundary','source_excitation','setup'])
def test_saved_or_live_definition_drift_refuses(tmp_path,change):
    canonical,mapping=canonical_and_mapping();path=tmp_path/'model.aedt'
    request=metadata.blocked_draft_request(canonical,mapping);notes=metadata.encode_blocked_draft_notes(request)
    if change=='payload':notes=notes.replace('650: m ','649: m ')
    project(path,notes,name='Wrong' if change=='wrong_design' else 'Model')
    native,_=fake_native(path,boundaries=['P1','Floquet'] if change=='boundary' else (),
                         excitations=['P1:1','Mode'] if change=='source_excitation' else (),setups=['Setup1'] if change=='setup' else ())
    if change=='wrong_path':native.oproject.GetName=lambda:'another'
    if change=='source':mapping['assets'][0]['object_names'][0]='AnotherScreen'
    with pytest.raises(ValueError):metadata.verify_blocked_draft_metadata(native,canonical,mapping,project_path=path)


def test_existing_nonempty_notes_preserved_and_exact_idempotent(tmp_path):
    canonical,mapping=canonical_and_mapping();path=tmp_path/'model.aedt';native,calls=fake_native(path)
    project(path,'Operator notes')
    with pytest.raises(ValueError,match='replace'):metadata.write_blocked_draft_metadata(native,canonical,mapping,existing_project_path=path)
    assert not calls
    notes=metadata.encode_blocked_draft_notes(metadata.blocked_draft_request(canonical,mapping));project(path,notes)
    assert metadata.write_blocked_draft_metadata(native,canonical,mapping,existing_project_path=path)['already_exact']
    assert not calls


def test_write_existing_copy_requires_exact_current_native_identity(tmp_path):
    canonical,mapping=canonical_and_mapping();path=tmp_path/'copy.aedt';project(path,'')
    native,calls=fake_native(tmp_path/'other.aedt')
    with pytest.raises(ValueError,match='identity'):metadata.write_blocked_draft_metadata(native,canonical,mapping,existing_project_path=path)
    assert not calls


@pytest.mark.parametrize('change',['duplicate','incomplete','other_design','nested_notes'])
def test_parser_rejects_ambiguous_or_incomplete_native_notes(tmp_path,change):
    path=tmp_path/'model.aedt'
    project(path,'test',name='Other' if change=='other_design' else 'Model',
            extra="Notes=''\n" if change=='duplicate' else '')
    if change=='incomplete':path.write_text("$begin 'AnsoftProject'\n$begin 'HFSSModel'\nNotes=$begin_cdata$test")
    if change=='nested_notes':project(path,'test',extra="$begin 'Nested'\nNotes=$begin_cdata$ignored$end_cdata$\n$end 'Nested'\n");assert metadata.saved_model_notes(path)=='test';return
    with pytest.raises(ValueError):metadata.saved_model_notes(path)


def test_ordered_role_mapping_and_supported_case_refusal():
    canonical,mapping=canonical_and_mapping();mapping['assets'][0]['object_names']=['Same','Same']
    with pytest.raises(ValueError,match='duplicate'):metadata.blocked_draft_request(canonical,mapping)
    supported=compile_spec(periodic())
    with pytest.raises(ValueError,match='mode cap'):metadata.blocked_draft_request(supported,mapping)


def test_notes_bound_is_explicit(monkeypatch):
    canonical,mapping=canonical_and_mapping();request=metadata.blocked_draft_request(canonical,mapping)
    monkeypatch.setattr(metadata,'MAX_NOTES_BYTES',100)
    with pytest.raises(ValueError,match='bound'):metadata.encode_blocked_draft_notes(request)
