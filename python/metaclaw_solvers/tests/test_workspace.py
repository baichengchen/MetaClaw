"""Geometry, numerical equations and owned-job contracts; no antenna solve."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from metaclaw_core.tests.test_antenna_scene import scene_fixture
from metaclaw_solvers.workspace_geometry import lower_scene,candidate_mask,box_edges
from metaclaw_solvers.workspace_contract import describe
from metaclaw_solvers.workspace_service import WorkspaceService,WorkspaceError,atomic_json


def test_exact_sheet_and_off_center_aperture_incidence_and_power_conjugacy():
    scene=scene_fixture(); lowered=lower_scene(scene)
    assert len(box_edges(lowered['axes_m'],scene['conductors'][0]['bounds_m']))==7
    port=lowered['port']; source=[lowered['design_edges'][i] for i in port['source_edges']]
    assert len(source)==4
    assert len({e[2] for e in source})==2  # both aperture boundaries, not centerline
    assert all(e[0]==0 for e in source)
    voltage=np.asarray(port['voltage_weights_m'])
    density=np.asarray(port['current_density_a_per_m2'])
    volume=[]
    for e in source:
        widths=[]
        for q,axis in enumerate(lowered['axes_m']):
            i=e[q+1]
            widths.append(axis[i+1]-axis[i] if q==e[0] else (axis[i+1]-axis[i-1])/2)
        volume.append(np.prod(widths))
    assert np.allclose(-density*np.asarray(volume),voltage,atol=1e-15)
    assert sum(voltage)==pytest.approx(-.002)
    assert not any(candidate_mask(lowered,{'id':'empty','conductor_ids':[]}))
    assert any(candidate_mask(lowered,{'id':'both','conductor_ids':['left','right']}))


def test_physical_change_preserved_and_feed_short_rejected():
    scene=scene_fixture(); changed=deepcopy(scene)
    for name,bounds in [('rise-left',[-.003,-.002,0,.001,0,0]),('rise-right',[.002,.003,0,.001,0,0]),
                        ('bridge',[-.003,.003,.001,.002,0,0])]:
        changed['conductors'].append({'id':name,'kind':'sheet','role':'design','bounds_m':bounds})
    lowered=lower_scene(changed)
    with pytest.raises(ValueError,match='galvanically shorts'):
        candidate_mask(lowered,{'id':'short','conductor_ids':['rise-left','rise-right','bridge']})
    bad=deepcopy(scene);bad['conductors'][2]['bounds_m'][0]-=.0001
    with pytest.raises(ValueError,match='mesh node'):lower_scene(bad)
    bad=deepcopy(scene);bad['mesh']['axes_m']['x'].insert(10,1e-19)
    with pytest.raises(ValueError):lower_scene(bad)


def test_material_law_and_horizon_never_silently_changed():
    from metaclaw_solvers.witwin_fdtd.workspace_scene import groups,conductivity
    scene=scene_fixture()
    assert len(groups(scene))==1
    mat=scene['materials'][0];mat['loss']={'kind':'loss_tangent','tan_delta':.02}
    assert groups(scene)==[[f] for f in scene['frequencies_hz']]
    assert conductivity(mat,4e9)==pytest.approx(2*conductivity(mat,2e9))
    mat['loss']={'kind':'conductivity','sigma_s_m':.123}
    assert conductivity(mat,4e9)==conductivity(mat,2e9)==.123
    mat['loss']={'kind':'conductivity','sigma_s_m':0.}
    with pytest.raises(ValueError,match='horizon was not shortened'):
        describe(scene,'witwin_maxwell',{'time_steps':10})
    with pytest.raises(ValueError,match='estimated_device_bytes'):
        describe(scene,'pngf',{'device_memory_bytes':1})


@pytest.mark.parametrize('change,reason',[
    (lambda s: s['materials'][0].update(mu_r=1.25), 'mu_r=1'),
    (lambda s: (s['materials'][0].pop('mu_r'),
                s['materials'][0].update(mu_r_diagonal=[1, 1.1, 1])), 'mu_r=1'),
    (lambda s: (s['materials'][0].pop('epsilon_r'),
                s['materials'][0].update(epsilon_r_diagonal=[3.2, 3.4, 3.2])), 'scalar epsilon_r'),
    (lambda s: s.update(boundary={'type':'faces','padding_m':.004,'faces':{
        **{axis+side:'pml' for axis in 'xyz' for side in ('_low','_high')},
        'z_high':'pec'}}), 'PML on all six'),
    (lambda s: s.update(excitations=[{'id':'drive','kind':'lumped_current',
                                     'port_id':'P1','amplitude_a':.02,'phase_rad':.3}]),
     'independent scene.excitations'),
])
def test_legacy_pngf_admission_rejects_ignored_physics(tmp_path,change,reason):
    from metaclaw_solvers.pngf_reference.workspace_contract import create_contract
    from metaclaw_solvers.pngf_reference.temple_parametric import geometry_contract,default_definition

    scene=scene_fixture();change(scene)
    fixture=geometry_contract(default_definition())
    with pytest.raises(ValueError,match=reason):
        describe(scene,'pngf')
    with pytest.raises(ValueError,match=reason):
        create_contract(scene,fixture)
    service=WorkspaceService(tmp_path/'jobs','pngf',config(tmp_path))
    readiness=service.readiness({'scene':scene,'solver':'pngf','settings':{}})
    assert not readiness['ready']
    assert any(reason in row['message'] for row in readiness['requirements'])
    service.close()


def test_legacy_pngf_explicit_six_pml_faces_remain_supported():
    from metaclaw_solvers.pngf_reference.workspace_contract import create_contract
    from metaclaw_solvers.pngf_reference.temple_parametric import geometry_contract,default_definition

    scene=scene_fixture()
    scene['boundary']={'type':'faces','padding_m':.004,'faces':{
        axis+side:'pml' for axis in 'xyz' for side in ('_low','_high')}}
    assert describe(scene,'pngf')[2]['preparation_strategy']=='reusable_design_bank'
    assert create_contract(scene,geometry_contract(default_definition()))['material_boxes']


def test_legacy_pngf_scalar_loss_tangent_still_reaches_native_material_box():
    from metaclaw_solvers.pngf_reference.workspace_contract import create_contract
    from metaclaw_solvers.pngf_reference.temple_parametric import geometry_contract,default_definition

    scene=scene_fixture();scene['materials'][0]['loss']={'kind':'loss_tangent','tan_delta':.02}
    contract=create_contract(scene,geometry_contract(default_definition()))
    assert contract['material_laws']==[0]
    assert contract['material_boxes'][0][-2:]==[3.2,.02]


@pytest.mark.parametrize('loss',[
    {'kind':'conductivity','sigma_s_m':.01},
    {'kind':'loss_tangent','tan_delta':.02},
])
def test_legacy_witwin_readiness_rejects_unbound_lossy_material(tmp_path,loss):
    scene=scene_fixture();scene['materials'][0]['loss']=loss
    with pytest.raises(ValueError,match='cannot bind nonzero conductivity or loss tangent'):
        describe(scene,'witwin_maxwell')
    service=WorkspaceService(tmp_path/'jobs','witwin_maxwell',config(tmp_path))
    readiness=service.readiness({'scene':scene,'solver':'witwin_maxwell','settings':{}})
    assert not readiness['ready']
    assert any('cannot bind nonzero conductivity or loss tangent' in row['message']
               for row in readiness['requirements'])
    service.close()


@pytest.mark.parametrize('change,reason',[
    (lambda s: s['materials'][0].update(mu_r=1.25), 'mu_r=1'),
    (lambda s: (s['materials'][0].pop('mu_r'),
                s['materials'][0].update(mu_r_diagonal=[1, 1.1, 1])), 'mu_r=1'),
    (lambda s: (s['materials'][0].pop('epsilon_r'),
                s['materials'][0].update(epsilon_r_diagonal=[3.2, 3.4, 3.2])), 'scalar epsilon_r'),
    (lambda s: s.update(excitations=[{'id':'drive','kind':'lumped_voltage',
                                     'port_id':'P1','amplitude_v':2.,'phase_rad':.3}]),
     'independent scene.excitations'),
])
def test_legacy_witwin_admission_rejects_unqualified_physics(tmp_path,change,reason):
    scene=scene_fixture();change(scene)
    with pytest.raises(ValueError,match=reason):
        describe(scene,'witwin_maxwell')
    service=WorkspaceService(tmp_path/'jobs','witwin_maxwell',config(tmp_path))
    readiness=service.readiness({'scene':scene,'solver':'witwin_maxwell','settings':{}})
    assert not readiness['ready']
    assert any(reason in row['message'] for row in readiness['requirements'])
    service.close()


def test_general_header_binds_material_law_and_preserves_legacy_template():
    from metaclaw_solvers.pngf_reference.workspace_contract import create_contract,header,validate_contract
    from metaclaw_solvers.pngf_reference.temple_parametric import geometry_contract,default_definition,_header
    from metaclaw_solvers.pngf_reference.preparation_pipeline import generate_source
    scene=scene_fixture();fixture=geometry_contract(default_definition())
    contract=create_contract(scene,fixture)
    source='#include "apf_solver.hpp"\n'+_header(fixture)+'int main(int argc, char **argv){}'
    generated=generate_source(source,contract,'int main(){return 0;}')
    assert 'METACLAW_WORKSPACE_V1' in generated and 'CFG_PML = 2;' in generated
    assert 'CFG3_MATERIAL_CONDUCTIVITY[] = {1}' in header(contract)
    assert fixture==geometry_contract(default_definition())
    corrupt=deepcopy(contract);corrupt['material_boxes'][0][-1]=99
    with pytest.raises(ValueError,match='physical scene'):validate_contract(corrupt)


def test_independent_cpu_solution_has_active_equation_and_direct_feed():
    from metaclaw_solvers.pngf_gpu.workspace_evaluator import independent_solution
    green=np.array([[4+1j,1],[1,3-1j]],dtype=np.complex128)
    incident=np.array([2,3],dtype=np.complex128);observation=np.array([1,2],dtype=np.complex128)
    value,residual=independent_solution(green,incident,observation,5,[True,False])
    assert value==pytest.approx(5-2/(4+1j)) and residual<1e-14
    assert independent_solution(green,incident,observation,5,[False,False])==(5+0j,0.)


def config(tmp_path):
    overlay=tmp_path/'overlay';overlay.mkdir()
    return {'python_executable':sys.executable,'native_package_dir':str(overlay),'env':{}}


def request(operation='prepare'):
    scene=scene_fixture()
    return {'scene':scene,'candidate':{'id':'initial','conductor_ids':scene['initial_conductor_ids']},
            'solver':'witwin_maxwell','settings':{},'operation':operation}


def test_service_rejects_paths_wrong_solver_and_legacy_owner(tmp_path):
    service=WorkspaceService(tmp_path/'jobs','witwin_maxwell',config(tmp_path),is_busy=lambda:True)
    with pytest.raises(WorkspaceError,match='owns this worker'):service.start(request())
    value=request();value['arbitrary_path']='x'
    with pytest.raises(WorkspaceError,match='exactly'):service.start(value)
    value=request();value['solver']='pngf'
    assert not service.readiness({k:value[k] for k in ('scene','solver','settings')})['ready']
    assert not list((tmp_path/'jobs').iterdir())


@pytest.mark.parametrize('mode',['completed','contradiction','cancel'])
def test_owned_process_completion_binding_and_cancellation(tmp_path,mode):
    """A temporary non-RF worker exercises process ownership, never native evidence."""
    from metaclaw_core.owned_process import popen
    script=tmp_path/'contract_worker.py'
    script.write_text('''import sys,time
from pathlib import Path
from metaclaw_solvers.workspace_records import read,write
p=Path(sys.argv[1]);r=read(p);mode=sys.argv[2]
if mode=='cancel':time.sleep(30)
result={'scene':r['scene'],'candidate':r['candidate'],'solver':r['solver'],'prepared':True}
if mode=='contradiction':result['candidate']={'id':'wrong','conductor_ids':[]}
write(p.parent/'worker-result.yaml',{'status':'succeeded','result':result})
''')
    def launch(args,**kwargs):
        # The temporary worker is outside the canonical source package; inherit
        # the same explicit package root a configured native worker receives.
        kwargs['env']['PYTHONPATH']=str(Path(__file__).resolve().parents[2])
        return popen([sys.executable,'-B',str(script),args[-1],mode],**kwargs)
    service=WorkspaceService(tmp_path/'jobs','witwin_maxwell',config(tmp_path),launcher=launch)
    row=service.start(request())
    if mode=='cancel':
        for _ in range(100):
            if service.get(row['id']).get('owned_pid'):break
            time.sleep(.01)
        service.cancel(row['id'])
    service.thread.join(10)
    result=service.get(row['id'])
    assert result['status']=={'completed':'succeeded','contradiction':'failed','cancel':'cancelled'}[mode]
    assert result['owned_process_released'] and not service.busy()
    assert (result['result'] is not None)==(mode=='completed')
    service.close()


def test_unknown_persisted_worker_never_adopted_or_killed(tmp_path):
    folder=tmp_path/'jobs'/('a'*32);folder.mkdir(parents=True)
    atomic_json(folder/'job.yaml',{'id':'a'*32,'status':'running','owned_pid':None})
    service=WorkspaceService(tmp_path/'jobs','witwin_maxwell',config(tmp_path))
    assert service.busy() and service.get('a'*32)['status']=='running'
    with pytest.raises(WorkspaceError):service.start(request())
