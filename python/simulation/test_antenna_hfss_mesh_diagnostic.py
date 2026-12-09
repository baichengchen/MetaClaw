"""Mesh-only ownership/reset/readback checks; fake meshes never qualify physics."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import math

import pytest
from simulation.adapters.hfss_construction import antenna_mesh_diagnostic as mesh
from simulation.adapters.hfss_construction.data_protocol import require_yaml_path,document_bytes
from simulation.simir.antenna_scene import validate_hfss_numerics


def controls():
    return {'cases':[{'id':'original_initial','skin_operations':'preserve_original'},
        {'id':'per_face_18','total_depth_m':9e-7,'layers':3,'surface_length_m':18e-6,'grouping':'per_face'}]}


def test_native_copied_face_area_accepts_only_one_adjacent_binary64_value():
    a={'model':{'bounds':[0,1]},'faces':{'Cu':[{'id':42,'center':[.5,0,0],'area':.30000000000000004}]}}
    b=deepcopy(a);b['faces']['Cu'][0]['area']=.3
    row=mesh.compare_physical(b,a)
    assert row['face_area_roundoff'][0]['binary64_representable_value_distance']==1
    b['faces']['Cu'][0]['area']=math.nextafter(.3,0)
    with pytest.raises(ValueError,match='more than one'):mesh.compare_physical(b,a)
    b=deepcopy(a);b['faces']['Cu'][0]['center'][0]=math.nextafter(.5,1)
    with pytest.raises(ValueError,match='exact center'):mesh.compare_physical(b,a)
    b=deepcopy(a);b['model']['bounds'][1]=math.nextafter(1.,2.)
    with pytest.raises(ValueError,match='physical geometry'):mesh.compare_physical(b,a)


@pytest.mark.parametrize('key,value',[
    ('layers',True),('layers',1),('total_depth_m',float('nan')),('surface_length_m',0),
    ('grouping','automatic'),('id','../escape'),('unknown',1)])
def test_mesh_diagnostic_controls_are_closed(key,value):
    spec=controls();spec['cases'][1][key]=value
    with pytest.raises(ValueError):mesh.controls(spec)


def test_mesh_only_requires_retained_volume_and_excludes_other_mutating_scenarios():
    value={'conductor_model':'volume','execution_policy':'isolated_readonly_dso_v1',
        'retained_export':{'action':'reopen_existing_solution_only','source_run_root':str(Path('tmp/original').resolve())},
        'mesh_only_diagnostic':controls()}
    assert validate_hfss_numerics(value)['mesh_only_diagnostic']==controls()
    for change in ({'conductor_model':'surface_impedance'},{'trace_rank_diagnostic':{}},
                   {'resident_fresh_repeats':1},{'execution_policy':'other'}):
        with pytest.raises(ValueError):validate_hfss_numerics(value|change)
    del value['retained_export']
    with pytest.raises(ValueError):validate_hfss_numerics(value)


@pytest.mark.parametrize('defect',['none','generate','wrong_pid','field_remains','geometry','material','source_profile',
    'profile_unstable','export','source_reset','lineage'])
def test_owned_mesh_lifecycle_never_analyzes_or_changes_source(tmp_path,monkeypatch,defect):
    calls=[];states={'HFSSDesign1':{'mesh':True,'fields':True,'matrix':True,'ops':['old'],'generated':False}}
    project=tmp_path/'owned.aedt';project.write_text('original retained definition')
    def app(name):
        state=states[name]
        def duplicate(target,save_after_duplicate):
            states[target]=deepcopy(states[name]);obj.design_name=target;calls.append(('duplicate',name,target));return True
        def clear(*args):
            assert name!='HFSSDesign1' and args==(['All'],False)
            state.update(mesh=False,fields=False,matrix=False);calls.append(('clear',name))
            if defect=='source_reset':states['HFSSDesign1']['fields']=False
        def generate(names):
            assert name!='HFSSDesign1' and names==['study_design']
            state.update(mesh=True,generated=True,fields=defect=='field_remains');calls.append(('GenerateMesh',name))
            return 1 if defect=='generate' else 0
        def delete(names):assert names==['old'];state['ops']=[]
        obj=SimpleNamespace(design_name=name,design_list=list(states),
            desktop_class=SimpleNamespace(aedt_process_id=123,port=456),
            oproject=SimpleNamespace(GetName=lambda:'owned'),save_project=lambda:True,
            duplicate_design=duplicate,odesign=SimpleNamespace(DeleteFullVariation=clear,GenerateMesh=generate,
                GetModule=lambda _:SimpleNamespace(GetOperationNames=lambda _:state['ops'],DeleteOp=delete)))
        return obj
    def factory(**kwargs):
        assert kwargs['new_desktop'] is False and kwargs['aedt_process_id']==123 and kwargs['port']==456
        obj=app(kwargs['design'])
        if defect=='wrong_pid':obj.desktop_class.aedt_process_id=321
        return obj
    def physical(obj,*args,**kwargs):
        return {'physical':('changed' if defect=='geometry' and obj.design_name!='HFSSDesign1' else 'original')}
    def materials(obj):return {'copper':'changed' if defect=='material' and obj.design_name!='HFSSDesign1' else '58MSm'}
    def saved(path,name,allowed):return {'length':{'value':'18um'},**{k:{} for k in states[name]['ops']}}
    def source_profile(obj,path):
        value=b'changed' if (defect=='source_profile' and path.name=='original-after.prof'
            or defect=='profile_unstable' and path.name=='original-before-second.prof') else b'original'
        path.write_bytes(value);return value
    def read_s(obj,solution,root,label,backend):
        path=root/(label+'.csv');path.write_text('original S');return {'s11_ri':[.3,.1],'native_files':[str(path)]}
    def solution_state(obj,*args):
        state=states[obj.design_name]
        return {'mesh':state['mesh'],'fields':{'last':state['fields']},'matrix_data':{'last':state['matrix']}}
    def apply(obj,doc,*args):
        settings=doc['metadata']['canonical_design']['request']['hfss_numerics']
        assert settings['copper_skin_operation_grouping']=='per_face'
        states[obj.design_name]['ops']=['new'];return {'operations':[{'name':'new'}]}
    def statistics(obj,name,path):path.write_text('actual mesh');return {'path':str(path)}
    def copper(obj,doc,built,path,backend,*,mesh_state):
        assert mesh_state=='generated_initial_without_fields'
        path.mkdir();out=path/'native.aedtplt';out.write_text('native tetrahedra')
        return {'native_files':[str(out)],'mesh_export_observed':defect!='export','errors':[]}
    def capture(obj,source,path):path.write_text('mesh definition');return {'artifact':{'path':str(path)}}
    monkeypatch.setattr(mesh.antenna_trace_rank,'physical_snapshot',physical)
    monkeypatch.setattr(mesh,'face_snapshot',lambda _: {'native_faces':'unchanged'})
    monkeypatch.setattr(mesh,'material_snapshot',materials);monkeypatch.setattr(mesh,'saved_mesh',saved)
    monkeypatch.setattr(mesh.antenna_trace_rank,'source_profile',source_profile)
    monkeypatch.setattr(mesh.antenna_trace_rank,'read_s',read_s)
    monkeypatch.setattr(mesh.antenna_resident,'solution_state',solution_state)
    monkeypatch.setattr(mesh.antenna_resident,'capture_project_definition',capture)
    monkeypatch.setattr(mesh.antenna_skin_mesh,'apply',apply)
    monkeypatch.setattr(mesh.antenna_skin_mesh,'verify_saved',lambda *a:[])
    monkeypatch.setattr(mesh.antenna_skin_mesh,'verify_reopened',lambda *a:{'verified':True})
    monkeypatch.setattr(mesh.antenna_skin_mesh,'export_copper_volume_mesh',copper)
    monkeypatch.setattr(mesh.antenna_isolation,'mesh_statistics',statistics)
    backend=SimpleNamespace(write_json_create_once=lambda p,v:require_yaml_path(p).write_bytes(document_bytes(v)),
        solver_error_message_snapshot=lambda _:[],solver_message_delta=lambda a,b:[])
    doc={'metadata':{'canonical_design':{'request':{'scene':{'frequencies_hz':[60e9]},
        'hfss_numerics':{'mesh_only_diagnostic':controls()}}},'antenna_finite_conductivity':{'representation':'volume'}}}
    built={'antenna_skin_mesh':{'operations':[{'name':'old'}]},'node_object_map':{},'literal_material_assignments':[]}
    built.update(original_native_run_id='original',retained_copy_lineage={
        'original_native_run_id':'original','original_project_path':str(tmp_path/'retained.aedt'),
        'owned_copy_path':str(project),'create_only_copy_observed':True,'fresh_solve_performed':False})
    if defect=='lineage':built['retained_copy_lineage']['original_project_path']=str(project)
    if defect=='none':
        result=mesh.run(app('HFSSDesign1'),doc,built,project,tmp_path/'out',backend=backend,hfss_factory=factory)
    else:
        with pytest.raises(ValueError):mesh.run(app('HFSSDesign1'),doc,built,project,tmp_path/'out',backend=backend,hfss_factory=factory)
        from simulation.adapters.hfss_construction.data_protocol import loads
        result=loads((tmp_path/'out/mesh-only-diagnostic.yaml').read_bytes())
    assert result['status']==('completed' if defect=='none' else 'failed')
    assert result['analyze_calls']==0 and result['fresh_rf_solve_performed'] is False
    assert states['HFSSDesign1']=={'mesh':True,'fields':defect!='source_reset','matrix':True,'ops':['old'],'generated':False}
    assert not any(name=='Analyze' for name,*rest in calls)
    if defect=='none':
        assert result['original_analysis_preserved'] and len(result['cases'])==2
        assert result['cases'][0]['skin_operations_changed'] is False
        assert result['cases'][1]['skin_operations_changed'] is True
    if defect in ('generate','field_remains','geometry','material','export'):
        assert result['original_analysis_preserved'] is True
    if defect in ('source_profile','source_reset'):assert result['original_analysis_preserved'] is False
    assert (tmp_path/'out/mesh-only-diagnostic.yaml').is_file()


def test_extended_readonly_design_roster_remains_explicit():
    from simulation.test_antenna_hfss_trace_rank import model_project
    raw=model_project(['HFSSDesign1','MC_MeshDiagnostic0','MC_MeshDiagnostic1'])
    allowed={'HFSSDesign1','MC_MeshDiagnostic0','MC_MeshDiagnostic1'}
    assert mesh.antenna_trace_rank.diagnostic_model_tree(raw,'MC_MeshDiagnostic1',allowed_designs=allowed)['assignments']['Name']=='MC_MeshDiagnostic1'
    with pytest.raises(ValueError):mesh.antenna_trace_rank.diagnostic_model_tree(raw,'MC_MeshDiagnostic1')


def test_mesh_helper_import_closure_requires_no_host_numpy_or_site_packages(tmp_path):
    import subprocess,sys
    from metaclaw_hfss.runtime.design_campaign import bound_simulation_support
    for name,source in bound_simulation_support().items():
        target=tmp_path/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes())
    script="""
import sys
sys.path.insert(0,sys.argv[1])
from simulation.adapters.hfss_construction import antenna_mesh_diagnostic,antenna_vector_probe
assert 'numpy' not in sys.modules
assert not any(name.split('.')[0] in ('pyaedt','ansys') for name in sys.modules)
print('mesh diagnostic native helper imports without site packages')
"""
    result=subprocess.run([sys.executable,'-I','-B','-S','-c',script,str(tmp_path/'hfss')],
        cwd=tmp_path,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stderr
