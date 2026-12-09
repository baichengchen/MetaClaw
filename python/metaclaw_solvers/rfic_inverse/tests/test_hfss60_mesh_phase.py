"""Prospective native mesh-phase fakes; no Desktop or real mesher is invoked."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from metaclaw_solvers.rfic_inverse import hfss60_mesh_phase as subject
from metaclaw_solvers.rfic_inverse.tests.test_hfss60_mesh_stats import PARTS, source


class FakeEditor:
    unit = 'mm'
    parts = PARTS
    inside = True
    def GetModelUnits(self):return self.unit
    def GetObjectsInGroup(self, name):
        assert name == 'Solids'
        return self.parts
    def GetPropertyValue(self, tab, name, property):
        assert (tab, property) == ('Geometry3DAttributeTab', 'Solve Inside') and name in self.parts
        return self.inside


class FakeDesign:
    setup = 'AntennaSetup'
    export_result = None
    mesh_result = 0
    write_stats = True
    text = source()
    def __init__(self):self.editor=FakeEditor();self.calls=[]
    def GetName(self):return 'CubeAntenna'
    def GetModule(self, name):
        assert name == 'AnalysisSetup'
        return SimpleNamespace(GetSetups=lambda:[self.setup])
    def SetActiveEditor(self,name):
        assert name == '3D Modeler'
        return self.editor
    def GenerateMesh(self, names):
        self.calls.append(('GenerateMesh',names))
        return self.mesh_result
    def ExportMeshStats(self, setup, variation, destination, selected):
        self.calls.append(('ExportMeshStats',setup,variation,destination,selected))
        if self.write_stats:Path(destination).write_text(self.text)
        return self.export_result
    def Analyze(self,*_):pytest.fail('No Analyze allowed')
    def AnalyzeAll(self,*_):pytest.fail('No AnalyzeAll allowed')


@pytest.fixture
def phase(tmp_path):
    design=FakeDesign()
    hfss=SimpleNamespace(odesign=design,oproject=SimpleNamespace(GetName=lambda:'cube'),
                        project_name='cube',design_name='CubeAntenna')
    calls=[]
    def action(hfss,setup,**kwargs):
        calls.append(kwargs)
        returned=hfss.odesign.GenerateMesh([setup.name])
        return dict(schema='metaclaw.hfss_resource_mesh/1',accepted=True,setup=setup.name,
                    generate_mesh_returncode=returned,native_analyze_started=False,
                    dso_selection_verified=True,dso_restore_verified=True)
    backend=SimpleNamespace(generate_mesh_with_resource_contract=action,
        solver_error_message_snapshot=lambda _:[],solver_message_delta=lambda a,b:[])
    kwargs=dict(expected_parts=PARTS,model_unit='mm',evidence_dir=tmp_path,
        resource_contract={'actual':'resource'},host_transaction={'actual':'host'},
        bound_runtime={'manifest_sha256':'existing-binding',
                       'manifest':{'files':{'hfss/runner.py':'existing-runner'}}},
        run_id='test',backend=backend,checkpoint=lambda:None)
    return hfss,SimpleNamespace(name='AntennaSetup'),kwargs,calls


def test_single_exact_generation_and_two_separate_inventory_exports(phase):
    hfss,setup,kwargs,calls=phase
    first=subject.generate_and_observe(hfss,setup,**kwargs)
    assert calls[0]['resource_contract']==kwargs['resource_contract']
    assert calls[0]['host_dso_transaction']==kwargs['host_transaction']
    assert hfss.odesign.calls[0]==('GenerateMesh',['AntennaSetup'])
    second=subject.observe_saved_reopen(hfss,setup=setup.name,expected_parts=PARTS,model_unit='mm',
        evidence_dir=kwargs['evidence_dir'],initial_inventory=first['initial_inventory'],checkpoint=lambda:None)
    assert [row[0] for row in hfss.odesign.calls]==['GenerateMesh','ExportMeshStats','ExportMeshStats']
    assert second['comparison']['total_tetrahedra']==7339
    for result in (first,second):
        assert result['mesh_pilot_completed'] is False and result['solver_execution_verified'] is False
        assert result['owned_cleanup_pending'] is True and result['physical_qualification'] is False


@pytest.mark.parametrize('returned',[False,True,1,None,'0'])
def test_only_literal_integer_zero_is_generation_success(phase,returned):
    hfss,setup,kwargs,_=phase;hfss.odesign.mesh_result=returned
    with pytest.raises(ValueError,match='resource receipt'):subject.generate_and_observe(hfss,setup,**kwargs)
    assert [row[0] for row in hfss.odesign.calls]==['GenerateMesh']


@pytest.mark.parametrize('field,value',[('accepted',False),('setup','other'),
    ('native_analyze_started',True),('dso_selection_verified',False),('dso_restore_verified',False)])
def test_resource_failure_prevents_statistics_success(phase,field,value):
    hfss,setup,kwargs,_=phase;original=kwargs['backend'].generate_mesh_with_resource_contract
    def changed(*args,**kw):
        result=original(*args,**kw);result[field]=value;return result
    kwargs['backend'].generate_mesh_with_resource_contract=changed
    with pytest.raises(ValueError,match='resource receipt'):subject.generate_and_observe(hfss,setup,**kwargs)


def test_missing_resource_integration_fails_without_native_calls(phase):
    hfss,setup,kwargs,_=phase;del kwargs['backend'].generate_mesh_with_resource_contract
    with pytest.raises(ValueError,match='not integrated'):subject.generate_and_observe(hfss,setup,**kwargs)
    assert not hfss.odesign.calls


@pytest.mark.parametrize('drift',['unit','roster','inside','setup','project','design'])
def test_uncached_model_drift_refuses_before_generation(phase,drift):
    hfss,setup,kwargs,_=phase
    if drift=='unit':hfss.odesign.editor.unit='um'
    elif drift=='roster':hfss.odesign.editor.parts=PARTS[:-1]
    elif drift=='inside':hfss.odesign.editor.inside=False
    elif drift=='setup':hfss.odesign.setup='other'
    elif drift=='project':hfss.project_name='other'
    else:hfss.design_name='other'
    with pytest.raises(ValueError):subject.generate_and_observe(hfss,setup,**kwargs)
    assert not hfss.odesign.calls


def test_new_native_error_refuses_statistics(phase):
    hfss,setup,kwargs,_=phase;kwargs['backend'].solver_message_delta=lambda *_:['native failure']
    with pytest.raises(ValueError,match='Fresh native errors'):subject.generate_and_observe(hfss,setup,**kwargs)
    assert [row[0] for row in hfss.odesign.calls]==['GenerateMesh']


@pytest.mark.parametrize('fault',['missing','return','malformed','stale'])
def test_invalid_or_stale_export_never_proves_mesh(phase,fault):
    hfss,setup,kwargs,_=phase
    if fault=='missing':hfss.odesign.write_stats=False
    elif fault=='return':hfss.odesign.export_result=True
    elif fault=='malformed':hfss.odesign.text='not mesh statistics'
    else:(kwargs['evidence_dir']/'initial-generated.mstat').write_text(source())
    with pytest.raises((ValueError,FileNotFoundError)):subject.generate_and_observe(hfss,setup,**kwargs)


def test_generation_exception_propagates_without_completion(phase):
    hfss,setup,kwargs,_=phase
    def broken(*_,**__):raise RuntimeError('Native mesher stopped')
    kwargs['backend'].generate_mesh_with_resource_contract=broken
    with pytest.raises(RuntimeError,match='mesher stopped'):subject.generate_and_observe(hfss,setup,**kwargs)
