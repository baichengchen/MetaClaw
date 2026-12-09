"""Fresh native export binding and offline replay; native acceptance stays separate."""
from copy import deepcopy
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import planar_native_export as export
from simulation.test_hfss_construction_planar_raw_boundary import example


class Editor:
    def __init__(self):
        self.units='mm'; self.roster={'sheet':'Sheets','reference':'Lines'}; self.object_id=7; self.face=8
    def GetModelUnits(self): return self.units
    def GetObjectsInGroup(self, group): return [k for k,v in self.roster.items() if v==group]
    def GetObjectIDByName(self, name): assert name=='sheet'; return self.object_id
    def GetFaceIDs(self, name): assert name=='sheet'; return [self.face]


def setup(tmp_path, *, phase='before-save', hole=False, fault=None):
    plan,raw=example(hole=hole); project=tmp_path/'saved.aedt';project.write_bytes(b'original project fixture')
    editor=Editor();calls=[]
    h=SimpleNamespace(project_file=str(project),design_name='Model',odesign=SimpleNamespace(GetDesignType=lambda:'HFSS'))
    def forbidden(*a,**k): pytest.fail('geometry observer must not save, solve, reopen or modify the model')
    h.save_project=h.analyze=h.close_project=forbidden
    def native_export(stem, folder, suffix, *, assignment_to_export):
        calls.append((stem,folder,suffix,assignment_to_export))
        assert stem=='native' and suffix=='.step' and assignment_to_export==['sheet']
        path=Path(folder)/(stem+suffix)
        if fault=='false': return False
        if fault!='missing': path.write_bytes(b'x'*(export.MAX_BYTES+1) if fault=='oversize' else raw)
        if fault=='object_identity': editor.object_id+=1
        if fault=='face_identity': editor.face+=1
        if fault=='roster': editor.roster['unexpected']='Sheets'
        if fault=='project': h.project_file=str(tmp_path/'different.aedt')
        if fault=='design': h.design_name='Elsewhere'
        if fault=='units': editor.units='cm'
        return True
    h.modeler=SimpleNamespace(oeditor=editor,export_3d_model=native_export)
    args=dict(name='sheet',output_dir=tmp_path,phase=phase,expected_project=str(project),expected_design='Model')
    return h,plan,args,calls


@pytest.mark.parametrize('phase',export.PHASES)
@pytest.mark.parametrize('hole',[False,True])
def test_fresh_export_and_complete_replay_preserve_project_bytes(tmp_path,phase,hole):
    h,plan,args,calls=setup(tmp_path,phase=phase,hole=hole)
    record=export.capture(h,plan,**args)
    record=json.loads(json.dumps(record))
    proof=export.replay(record,plan=plan,**args)
    assert proof['verified'] and proof['hole_count']==int(hole)
    assert record['native_snapshot']['object_id']==7 and record['native_snapshot']['face_ids']==[8]
    assert not record['readiness_granted'] and record['ownership_and_validation_require_controller_evidence']
    assert len(calls)==1 and Path(h.project_file).read_bytes()==b'original project fixture'
    with pytest.raises(FileExistsError):export.capture(h,plan,**args)
    assert len(calls)==1


@pytest.mark.parametrize('fault',['false','missing','oversize','object_identity','face_identity','roster','project','design','units'])
def test_bad_export_or_mutated_native_identity_is_never_accepted(tmp_path,fault):
    h,plan,args,calls=setup(tmp_path,fault=fault)
    with pytest.raises(ValueError):export.capture(h,plan,**args)
    assert len(calls)==1
    assert not list(tmp_path.rglob('*receipt*'))


@pytest.mark.parametrize('fault',['phase','relative_project','wrong_project','missing_reopened_project','design','source_units','source_size','solid'])
def test_invalid_context_rejects_before_export(tmp_path,fault):
    h,plan,args,calls=setup(tmp_path)
    if fault=='phase':args['phase']='after-solve'
    if fault=='relative_project':args['expected_project']='saved.aedt'
    if fault=='wrong_project':args['expected_project']=str(tmp_path/'elsewhere.aedt')
    if fault=='missing_reopened_project':args['phase']='after-reopen';Path(h.project_file).unlink()
    if fault=='design':args['expected_design']='Other'
    if fault=='source_units':plan['model_unit']='cm'
    if fault=='source_size':plan['loops'][0]['points_model_decimal']*=501
    if fault=='solid':h.modeler.oeditor.roster['sheet']='Solids'
    with pytest.raises(ValueError):export.capture(h,plan,**args)
    assert calls==[]


@pytest.mark.parametrize('fault',['certificate','phase','path','plan','admission','identity','bytes','same_size_geometry','missing_export'])
def test_replay_recomputes_certificate_and_keeps_lifecycle_scope_closed(tmp_path,fault):
    h,plan,args,calls=setup(tmp_path,hole=True)
    record=export.capture(h,plan,**args);record=deepcopy(record)
    if fault=='certificate':record['geometry']['native_vertex_count']-=1
    if fault=='phase':record['phase']='final-location'
    if fault=='path':record['export']='../../other.step'
    if fault=='plan':record['source_plan']['hole_count']=0
    if fault=='admission':record['readiness_granted']=True
    if fault=='identity':record['native_snapshot']['object_id']=True
    if fault=='bytes':record['export_bytes']+=1
    path=tmp_path/record['export'] if fault!='path' else tmp_path/'unused'
    if fault=='same_size_geometry':
        raw=path.read_bytes();mutated=re.sub(rb'(ADVANCED_FACE\([^;]+,)\.T\.',rb'\1.F.',raw,count=1)
        assert mutated!=raw and len(mutated)==len(raw);path.write_bytes(mutated)
    if fault=='missing_export':path.unlink()
    with pytest.raises(ValueError):export.replay(record,plan=plan,**args)
    assert len(calls)==1


def test_phase_exports_are_separate_and_cannot_stand_in_for_another_reopen(tmp_path):
    h,plan,args,calls=setup(tmp_path)
    records=[export.capture(h,plan,**{**args,'phase':phase}) for phase in export.PHASES]
    assert len({r['export'] for r in records})==3 and len(calls)==3
    for record,phase in zip(records,export.PHASES):
        export.replay(record,plan=plan,**{**args,'phase':phase})
    with pytest.raises(ValueError,match='lifecycle binding'):
        export.replay(records[0],plan=plan,**{**args,'phase':'after-reopen'})
