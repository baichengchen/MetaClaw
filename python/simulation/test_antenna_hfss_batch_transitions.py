"""Owned contained batch per declared patch transition; fakes only, no native solve."""
import ast
import json
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import antenna_batch_solve as batch
from simulation.adapters.hfss_construction import antenna_transitions as transitions
from simulation.simir.antenna_scene import build_antenna_scene
from simulation.test_antenna_hfss_batch_solve import spec
from simulation.test_antenna_hfss_transitions import patch_request

CREATED='2026-10-11T05:00:00.000+00:00'
BINDING={'manifest_sha256':'existing-product-binding'}
BEFORE='transition_reopened_before_solve'
AFTER='transition_batch_reopened_after_solve'


def document(*, batch_resources=True):
    request=patch_request()
    if batch_resources:request['hfss_numerics']['batch_resources']=spec()
    return build_antenna_scene(request,created_at=CREATED)['simir']


def lifecycle(tmp_path, monkeypatch, doc, *, fault=None):
    from simulation.adapters.hfss_construction import workflow,material_assignment,mesh_operations,canonical_design
    state={'projects':['Primary'],'closed':[],'opened':[],'solves':[],'batch':[],'reopened':[],'readbacks':[],
        'exports':[],'statistics':[]}
    def close(name):
        assert name in state['projects'];state['projects'].remove(name);state['closed'].append(name)
    def reopen(path):
        name=Path(path).stem;assert name not in state['projects']
        state['projects'].append(name);state['opened'].append(name);return SimpleNamespace(GetName=lambda:name)
    desktop=SimpleNamespace(aedt_process_id=111,port=222,odesktop=SimpleNamespace(
        GetProjectList=lambda:list(state['projects']),CloseProject=close,OpenProject=reopen))
    primary=SimpleNamespace(desktop_class=SimpleNamespace(aedt_process_id=111,port=222),
        oproject=SimpleNamespace(GetName=lambda:'Primary'),save_project=lambda:True)
    class Modeler(dict):
        @property
        def object_names(self):return list(self)
    module=SimpleNamespace(GetExcitations=lambda:['P1:1','Lumped Port'],GetBoundaries=lambda:['open','Radiation'],
        GetSetups=lambda:['study_design'],GetSweeps=lambda name:['DesignSweep'])
    def application(name,generation):
        return SimpleNamespace(generation=generation,desktop_class=SimpleNamespace(aedt_process_id=111,port=222),
            modeler=Modeler(),oproject=SimpleNamespace(GetName=lambda:name),
            odesign=SimpleNamespace(GetModule=lambda key:module,GetName=lambda:'HFSSDesign1'),
            get_setup=lambda key:SimpleNamespace(name=key),save_project=lambda:True)
    apps={}
    def factory(**kwargs):
        assert kwargs['new_desktop'] is False and kwargs['close_on_exit'] is False
        assert kwargs['port']==222 and kwargs['aedt_process_id']==111 and kwargs['design']=='HFSSDesign1'
        name=kwargs['project']
        if name not in state['projects']:state['projects'].append(name)
        if name not in apps:apps[name]=application(name,'resident')
        return apps[name]
    def build(app,target,input_dir,path,backend):
        Path(path).write_text('owned native test project')
        mapping={node['id']:[node['id']] for node in target['nodes']}
        app.modeler.update({name:name for name in mapping})
        return {'accepted':True,'node_object_map':mapping,'literal_material_assignments':[]}
    monkeypatch.setattr(workflow,'build_one',build)
    monkeypatch.setattr(material_assignment,'verify_reopened_assignments',lambda *a:{'assignments':[]})
    monkeypatch.setattr(mesh_operations,'verify_reopened_mesh',lambda *a:{'operations':[]})
    monkeypatch.setattr(canonical_design,'reopen_mesh_record',lambda built:{'operations':[]})
    def ports(app,simir,mapping,path,*,phase):
        state['readbacks'].append(('ports',phase,app));return {'native':'port','phase':phase}
    def power(app,simir,built,path,*,phase):
        state['readbacks'].append(('power',phase,app))
        if fault=='readback' and phase==AFTER:raise ValueError('native power readback test failure')
        return {'source':{'native':'unit source','phase':phase,'generation':app.generation}}
    monkeypatch.setattr(transitions.antenna_ports,'verify',ports)
    monkeypatch.setattr(transitions.antenna_power,'verify',power)
    monkeypatch.setattr(transitions.antenna_rf,'verify_saved_sweep',lambda *a:{'frequencies_hz':[60e9]})
    def resident_solve(app,setup,folder,**kwargs):
        state['solves'].append(kwargs)
        p=folder/'isolated-native.prof';p.write_text('fresh matrix solve')
        return {'native_matrix_sizes':[100],'native_phase_times':[{'phase':'Initial Meshing'}],'profile_path':str(p)}
    monkeypatch.setattr(transitions.antenna_isolation,'solve',resident_solve)
    def batch_run(hfss,desktop_,setup,simir,project_path,output_dir,*,bound_runtime,backend,ownership,protected,hfss_factory):
        state['batch'].append(dict(hfss=hfss,desktop=desktop_,setup=setup,simir=simir,project_path=project_path,
            output_dir=output_dir,bound_runtime=bound_runtime,backend=backend,ownership=ownership,protected=protected,
            hfss_factory=hfss_factory))
        name=Path(project_path).stem
        assert state['projects']==[name] and setup.name=='study_design' and hfss.oproject.GetName()==name
        assert batch.selected(simir)==spec()
        desktop_.odesktop.CloseProject(name)
        root=Path(output_dir)/'owned-batch';root.mkdir(exist_ok=False)
        for file in ('native.log','stdout.log','stderr.log','native.prof','batch-solve.yaml'):
            (root/file).write_text('native batch '+file)
        time.sleep(.05)
        if fault=='batch':raise RuntimeError('native batch test failure')
        desktop_.odesktop.OpenProject(str(project_path))
        reopened=application(name,'batch');reopened.modeler.update(hfss.modeler)
        if fault=='reopen':reopened.desktop_class.aedt_process_id=999
        state['reopened'].append(reopened)
        solve={'schema':'metaclaw.hfss-owned-batch-solve/1','status':'completed','accepted':True,
            'native_batch_completed':True,'native_analyze_completed':True,'fresh_solve_performed':True,
            'analyze_setup_returned_true':False,'requested_cores':8,'requested_gpus':0,
            'matrix_solve_core_counts':[4] if fault=='allocation' else [8],'observed_core_counts':[8],
            'native_matrix_sizes':[100],
            'native_phase_times':([{'phase':'Solution Process','seconds':5}] if fault=='meshing' else
                [{'phase':'Initial Meshing','seconds':1},{'phase':'Solution Process','seconds':5}]),
            'profile_path':str(root/'native.prof'),'files':sorted(str(p) for p in root.rglob('*') if p.is_file()),
            'native_elapsed_seconds':.05,'solve_wall_seconds':.05,
            'solve_wall_scope':'batch process startup, project load, license wait, native solve and process exit'}
        return reopened,reopened.get_setup('study_design'),solve
    monkeypatch.setattr(transitions.antenna_batch_solve,'run',batch_run)
    def statistics(app,setup,path):
        state['statistics'].append(app);path.write_text('native stats');return {'path':str(path)}
    monkeypatch.setattr(transitions.antenna_isolation,'mesh_statistics',statistics)
    def export(app,target,setup,source,path,backend,**kwargs):
        state['exports'].append(dict(app=app,source=source,context=kwargs['power_context']))
        path.write_text('native RF test export');raw=path.with_name('raw.csv');raw.write_text('native raw')
        powers=[]
        for name in ('radiation','copper','dielectric'):
            p=path.with_name(name+'.fld');p.write_text('native power');powers.append({'raw_path':str(p)})
        return {'power':{'native_integrals':powers},'native_observation_path':str(raw)}
    monkeypatch.setattr(transitions.antenna_rf,'export',export)
    backend=SimpleNamespace(require_windows_result_path_budget=lambda *a,**kw:None,
        write_json_create_once=lambda path,value:Path(path).write_text(json.dumps(value)),
        verify_node_geometry_readback=lambda *a:{'native':'geometry'},
        setup_evidence_policy_spec=lambda *a:{'valid':True},solver_error_message_snapshot=lambda *a:[],
        solver_message_delta=lambda *a:[],strict_convergence_evidence=lambda *a:{'accepted':False})
    ownership={'process':{'process_id':111},'owned_processes':[]};protected=[]
    def run(**overrides):
        arguments={'bound_runtime':BINDING,'ownership':ownership,'protected':protected}|overrides
        return transitions.run(desktop,primary,doc,tmp_path,tmp_path,backend=backend,hfss_factory=factory,**arguments)
    return SimpleNamespace(doc=doc,state=state,desktop=desktop,primary=primary,backend=backend,factory=factory,
        ownership=ownership,protected=protected,run=run)


def test_each_declared_transition_runs_contained_batch_and_reuses_reopened_app(tmp_path,monkeypatch):
    fake=lifecycle(tmp_path,monkeypatch,document());state=fake.state
    result=fake.run()
    assert state['solves']==[] and len(state['batch'])==2
    assert result['solve_route']=='owned_batch' and result['batch_resources']==spec()
    rows=result['results'];roster=transitions.cases(fake.doc)
    assert [row['status'] for row in rows]==['completed','completed']
    assert [row['completed_analyze_calls_after'] for row in rows]==[2,3]
    assert [row['case_id'] for row in rows]==['C01','C07']
    assert all(row['solve_route']=='owned_batch' and row['batch_resources']==spec() and row['session_process_id']==111
               and row['scientifically_qualified'] is False for row in rows)
    assert all(row['reuse']=={'desktop':True,'mesh':False,'factorization':False,'basis':False,'saved_answer':False} for row in rows)
    for index,(call,row,case) in enumerate(zip(state['batch'],rows,roster),1):
        folder=tmp_path/('fixed-transition-%03d'%index)
        assert call['output_dir']==folder and call['project_path']==folder/'project'/('Transition%03d.aedt'%index)
        assert call['bound_runtime'] is BINDING and call['ownership'] is fake.ownership and call['protected'] is fake.protected
        assert call['hfss_factory'] is fake.factory and call['backend'] is fake.backend and call['desktop'] is fake.desktop
        assert call['hfss'].generation=='resident' and call['setup'].name=='study_design'
        assert call['simir']==case['simir'] and call['simir']['metadata']['canonical_design']['request']['candidate']['id']==row['case_id']
        assert 'hfss_transitions' not in call['simir']['metadata']['canonical_design']['request']
        reopened=state['reopened'][index-1]
        assert state['exports'][index-1]['app'] is reopened and state['statistics'][index-1] is reopened
        assert state['exports'][index-1]['source']['requested_expression']=='dB(S(1,1))'
        assert state['exports'][index-1]['context']['source']=={'native':'unit source','phase':AFTER,'generation':'batch'}
        assert state['exports'][index-1]['context']['built'] is row['construction']
        assert row['native_reopen']['antenna_power']['source']['generation']=='resident'
        assert row['batch_reopen']['antenna_power']['source']['generation']=='batch'
        assert set(row['batch_reopen'])=={'geometry','materials','mesh','antenna_ports','antenna_power'}
        assert row['batch_reopen']['antenna_ports']['phase']==AFTER and row['native_reopen']['antenna_ports']['phase']==BEFORE
        assert row['solve']['native_batch_completed'] is True and row['solve']['requested_cores']==8
        assert row['total_seconds']>=.04 and 'contained batch process startup' in row['timing_scope']
        assert row['convergence']=={'accepted':False}
    phases=[(kind,phase,app.generation) for kind,phase,app in state['readbacks']]
    assert phases==[('ports',BEFORE,'resident'),('power',BEFORE,'resident'),('ports',AFTER,'batch'),('power',AFTER,'batch')]*2
    assert state['closed']==['Primary']+['Transition001']*3+['Transition002']*3 and state['projects']==[]
    assert state['opened']==['Transition001','Transition001','Transition002','Transition002']
    files=result['files']
    assert len(files)==len(set(files)) and all(Path(path).is_file() for path in files)
    for index in (1,2):
        root=tmp_path/('fixed-transition-%03d'%index)/'owned-batch'
        assert all(str(root/name) in files for name in ('native.log','stdout.log','stderr.log','native.prof','batch-solve.yaml'))
        assert str(tmp_path/('fixed-transition-%03d'%index)/'transition-result.yaml') in files
    assert len([path for path in files if path.endswith('.fld')])==6
    assert not any(Path(path).name=='isolated-native.prof' for path in files)


@pytest.mark.parametrize('fault,message',[('batch','native batch test failure'),('reopen','outside the owned Desktop'),
    ('readback','native power readback test failure'),('allocation','allocation evidence differs'),
    ('meshing','lacks new meshing')])
def test_batch_reopen_readback_or_allocation_failure_retains_failed_row_and_no_later_case(tmp_path,monkeypatch,fault,message):
    fake=lifecycle(tmp_path,monkeypatch,document(),fault=fault);state=fake.state
    with pytest.raises((ValueError,RuntimeError),match=message):fake.run()
    assert state['solves']==[] and len(state['batch'])==1 and state['exports']==[] and state['statistics']==[]
    row=json.loads((tmp_path/'fixed-transition-001/transition-result.yaml').read_text())
    assert row['status']=='failed' and message in row['error']['message']
    assert row['completed_analyze_calls_after']==1 and row['solve_route']=='owned_batch'
    assert row['scientifically_qualified'] is False and row['total_seconds']>=.04
    assert ('solve' in row)==(fault=='meshing') and 'power' not in row and 'rf_result' not in row
    assert not (tmp_path/'fixed-transition-002').exists()
    assert (tmp_path/'fixed-transition-001/owned-batch/batch-solve.yaml').is_file()
    assert state['closed'][:2]==['Primary','Transition001']
    if fault=='batch':
        assert state['projects']==[] and state['opened']==['Transition001']
    else:
        assert state['projects']==['Transition001'] and state['opened']==['Transition001','Transition001']


def test_missing_runtime_binding_fails_before_any_desktop_action(tmp_path,monkeypatch):
    fake=lifecycle(tmp_path,monkeypatch,document())
    for missing in ('bound_runtime','ownership','protected'):
        with pytest.raises(ValueError,match='exact owned runtime binding'):fake.run(**{missing:None})
    assert fake.state['closed']==[] and fake.state['batch']==[] and fake.state['projects']==['Primary']
    assert not (tmp_path/'fixed-transition-001').exists()


def test_patch_transitions_without_batch_resources_keep_resident_route(tmp_path,monkeypatch):
    fake=lifecycle(tmp_path,monkeypatch,document(batch_resources=False));state=fake.state
    result=fake.run(bound_runtime=None,ownership=None,protected=None)
    assert state['batch']==[] and len(state['solves'])==2 and result['solve_route']=='resident_isolated_analyze'
    assert all(call['require_fresh_profile'] is True for call in state['solves'])
    assert [(phase,app.generation) for kind,phase,app in state['readbacks']]==[(BEFORE,'resident')]*4
    assert all(export['context']['source']['phase']==BEFORE for export in state['exports'])
    assert all('batch_reopen' not in row and 'batch_resources' not in row for row in result['results'])
    assert state['closed']==['Primary']+['Transition001']*2+['Transition002']*2


def test_canonical_dispatcher_forwards_one_exact_binding_to_primary_batch_and_transitions():
    from simulation.adapters.hfss_construction import canonical_design
    tree=ast.parse(Path(canonical_design.__file__).read_text(encoding='utf-8'))
    dispatch=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='dispatch')
    calls={}
    for node in ast.walk(dispatch):
        if (isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name)
                and node.func.attr=='run' and node.func.value.id in ('antenna_batch_solve','antenna_transitions')):
            assert node.func.value.id not in calls
            calls[node.func.value.id]={'args':[ast.unparse(a) for a in node.args],
                'keywords':{kw.arg:ast.unparse(kw.value) for kw in node.keywords}}
    assert set(calls)=={'antenna_batch_solve','antenna_transitions'}
    binding={'bound_runtime':'bound_runtime','ownership':'ownership','protected':'protected','backend':'backend','hfss_factory':'Hfss'}
    assert calls['antenna_batch_solve']['keywords']==binding
    assert calls['antenna_transitions']['keywords']==dict(binding,canonical_sequence='canonical_sequence')
    assert calls['antenna_batch_solve']['args']==['hfss','desktop','setup','simir','project_path','export_dir']
    assert calls['antenna_transitions']['args']==['desktop','hfss','simir','export_dir','Path(input_path).parent']


@pytest.mark.parametrize('reject_ack',[False,True])
def test_canonical_handshake_precedes_build_and_follows_exports_and_project_close(tmp_path,monkeypatch,reject_ack):
    fake=lifecycle(tmp_path,monkeypatch,document());events=[]
    class Sequence:
        def begin(self,index,request):
            assert not (tmp_path/('fixed-transition-%03d'%index)).exists()
            assert fake.state['projects']==(['Primary'] if index==1 else []) and len(fake.state['batch'])==index-1
            events.append(('ready',index))
        def finish(self,index,*,transition,files):
            assert transition['status']=='completed' and len(fake.state['exports'])==index
            assert fake.state['projects']==[] and Path(transition['rf_result']['path']).is_file()
            events.append(('output',index))
            if reject_ack:raise InterruptedError('parent rejected complete output')
    if reject_ack:
        with pytest.raises(InterruptedError):fake.run(canonical_sequence=Sequence())
        assert events==[('ready',1),('output',1)] and len(fake.state['batch'])==1
        assert not (tmp_path/'fixed-transition-002').exists()
    else:
        fake.run(canonical_sequence=Sequence())
        assert events==[('ready',1),('output',1),('ready',2),('output',2)]
