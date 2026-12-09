"""No-launch curved-source/native-save contracts; fixtures are not native evidence."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import os
import subprocess
import sys
import tempfile
import pytest
from simulation.adapters.hfss_construction import coax_coupling as coax,coax_curvature as curved
from simulation.test_hfss_coax_resume import records


@pytest.fixture
def scratch():
    root=Path(__file__).parents[2]/'tmp';root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='coax-curvature-',dir=root)as directory:yield Path(directory)


def source(index=0):
    s=records()[1];c=s['metadata']['coax_coupling'];c['mesh_index']=index;c['numerical_surface']=coax.curved_surface_hints(index)
    for row in s['studies'][0]['mesh']['local_refinements']:row['max_cell_size']['value']=.1 if row['target']=='inner_conductor'else.3
    return s


def native_text():
    return """$begin 'AnsoftProject'
$begin 'HFSSModel'
$begin 'MeshSetup'
$begin 'MeshSettings'
$begin 'GlobalSurfApproximation'
CurvedSurfaceApproxChoice='ManualSettings'
SurfDevChoice=2
SurfDev='0.00039mm'
NormalDevChoice=2
NormalDev='3deg'
AspectRatioChoice=2
AspectRatio=10
$end 'GlobalSurfApproximation'
$begin 'GlobalCurvilinear'
Apply=true
$end 'GlobalCurvilinear'
$begin 'GlobalModelRes'
UseAutoLength=true
$end 'GlobalModelRes'
MeshMethod='Auto'
UseLegacyFaceterForTauVolumeMesh=false
DynamicSurfaceResolution=false
UseFlexMeshingForTAUvolumeMesh=false
UseAlternativeMeshMethodsAsFallBack=true
AllowPhiForLayeredGeometry=true
$end 'MeshSettings'
$end 'MeshSetup'
$end 'HFSSModel'
$end 'AnsoftProject'
"""


def test_distinct_three_level_curved_source_preserves_physics_and_cannot_resume_old_mesh():
    for i in range(3):
        s=source(i);assert coax.plan(s)['accepted']and coax.plan(s)['profile']==coax.CURVED_PROFILE
        assert coax.second_order_setup_properties(s)=={'PortAccuracy':.25}
        assert curved.policy(s)['surface_deviation']==dict(value=[.39,.195,.0975][i],unit='um')
    s=source();original=records()[1]
    for key in ['nodes','materials','excitations','boundaries','frames']:assert s.get(key)==original.get(key)
    for key,value in [('curvilinear',False),('dynamic_surface_resolution',True),('aspect_ratio',12.)]:
        changed=deepcopy(s);changed['metadata']['coax_coupling']['numerical_surface'][key]=value
        assert not coax.plan(changed)['accepted']
    changed=deepcopy(s);changed['metadata']['coax_coupling']['retained_export']={}
    assert not coax.plan(changed)['accepted']
    changed=deepcopy(s);changed['studies'][0]['mesh']['local_refinements'][0]['max_cell_size']['value']=.15
    assert not coax.plan(changed)['accepted']


def test_native_setter_only_binds_global_manual_controls_and_never_generates_mesh():
    calls=[]
    class Mesh:
        def assign_initial_mesh(self,**kwargs):calls.append(kwargs);return True
        def __getattr__(self,key):raise AssertionError('No mesh/solve operation allowed: '+key)
    result=curved.apply(SimpleNamespace(mesh=Mesh()),source())
    assert result['setter_returned_true']and not result['properties_verified']
    assert calls==[dict(method='Auto',surface_deviation='0.39000000000000001um',normal_deviation='3deg',aspect_ratio=10.,
        curvilinear=True,flex_mesh=False,fallback=True,phi=True,auto_model_resolution=True)]


def test_actual_saved_and_reopened_quantity_readbacks_are_semantic_and_fail_closed(scratch):
    path=scratch/'native.aedt';raw=native_text();path.write_text(raw)
    for phase in ['saved_before_reopen','fresh_reopen_before_analyze','fresh_reopen_after_analyze']:
        result=curved.verify_saved(source(),path,phase=phase)
        assert result['verified']and not result['cached_PyAEDT_properties_used']
    for before,after in [("'0.00039mm'","'3.9e-7meter'"),("NormalDev='3deg'","NormalDev='0.05235987755982989rad'"),("NormalDev='3deg'","NormalDev='3.0000000000000004deg'"),('AspectRatio=10','AspectRatio=1e1')]:
        path.write_text(raw.replace(before,after));assert curved.verify_saved(source(),path,phase='saved_before_reopen')['verified']
        assert curved.verify_saved(source(),path,phase='fresh_reopen_after_analyze')['verified']
    for before,after in [("'0.00039mm'","'0.0003901mm'"),("'0.00039mm'","'nanmm'"),("'0.00039mm'","'1e-999mm'"),
        ("NormalDev='3deg'","NormalDev='3.01deg'"),("NormalDev='3deg'","NormalDev='nandeg'"),("NormalDev='3deg'","NormalDev='1e-999deg'"),("NormalDev='3deg'",'NormalDev=3'),
        ('Apply=true','Apply=false'),('DynamicSurfaceResolution=false','DynamicSurfaceResolution=true'),
        ('SurfDevChoice=2','SurfDevChoice=1'),('AspectRatio=10','AspectRatio=10.1'),
        ('AspectRatio=10','AspectRatio=nan'),('AspectRatio=10','AspectRatio=1e-999'),
        ('Apply=true','Apply=true\nApply=false')]:
        path.write_text(raw.replace(before,after))
        with pytest.raises((ValueError,RuntimeError)):curved.verify_saved(source(),path,phase='fresh_reopen_before_analyze')
        with pytest.raises((ValueError,RuntimeError)):curved.verify_saved(source(),path,phase='fresh_reopen_after_analyze')
    path.write_text(raw)
    with pytest.raises(ValueError):curved.verify_saved(source(),path,phase='invented_phase')


def test_curved_generated_runner_isolated_preflight_no_simulation_import_or_native(scratch):
    from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script
    (scratch/'source.json').write_text(json.dumps(source()))
    (scratch/'runner.py').write_text(render_hfss_pyaedt_script(),encoding='utf-8')
    code="""import importlib.util,sys
from pathlib import Path
r=Path.cwd();s=importlib.util.spec_from_file_location('bound',r/'runner.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
m.main(['--input',str(r/'source.json'),'--project',str(r/'p.aedt'),'--preflight','--version','2024.2','--evidence-dir',str(r/'e')])
v=m.native_data.loads((r/'e/hfss-run-report.yaml').read_bytes());checks={x['name']:x for x in v['checks']}
for name in ['generic_native_solve_profile_admissible','setup_lowering_contracts_valid','outputs_lowering_valid','source_boundary_lowering_valid']:assert checks[name]['success'],checks[name]
assert not any(n=='simulation' or n.startswith('simulation.') for n in sys.modules)
"""
    run=subprocess.run([sys.executable,'-S','-c',code],cwd=scratch,env=dict(os.environ,PYTHONPATH=''),capture_output=True,text=True,timeout=60)
    assert run.returncode==0,run.stdout+'\n'+run.stderr
