"""Auxiliary source readback, complex voltage and fixed-state comparison guards."""
from copy import deepcopy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from simulation.adapters.hfss_construction.data_protocol import require_yaml_path, document_bytes

from metaclaw_core.antenna_coupon_contract import coupon_scene
from simulation.adapters.hfss_construction import antenna_trace_rank as trace
from simulation.adapters.hfss_construction import saved_planar


def spec():
    return dict(waves=[dict(polarization=[math.sqrt(.5),math.sqrt(.5),0.],propagation_vector=[0.,0.,-1.],
        origin_m=[0.,0.,0.],amplitude_v_m=10000.),
        dict(polarization=[.8*math.sqrt(.5),math.sqrt(.5),.6*math.sqrt(.5)],propagation_vector=[.6,0.,-.8],
        origin_m=[0.,0.,0.],amplitude_v_m=10000.)],samples_per_axis=[16,32])


def model_project(names):
    return ("$begin 'AnsoftProject'\n"+''.join(
        "$begin 'HFSSModel'\nName='"+name+"'\n$begin 'Solutions'\nFieldType='NoIncidentWave'\n"
        "$end 'Solutions'\n$end 'HFSSModel'\n" for name in names)+"$end 'AnsoftProject'\n").encode()


def test_diagnostic_selects_exact_duplicate_design_without_weakening_normal_parser():
    raw=model_project(['HFSSDesign1','MC_TraceRank'])
    for name in ('HFSSDesign1','MC_TraceRank'):
        assert trace.diagnostic_model_tree(raw,name)['assignments']['Name']==name
    with pytest.raises(ValueError,match='resolved 2 times'):saved_planar._model_tree(raw,'HFSSDesign1')
    assert trace.diagnostic_model_tree(model_project(['HFSSDesign1']),'HFSSDesign1')


@pytest.mark.parametrize('failure',['none','owner','foreign_pid','profile','current_export','restore'])
def test_retained_auxiliary_terminal_extraction_never_analyzes_and_restores_sources(tmp_path,monkeypatch,failure):
    from simulation.adapters.hfss_construction import antenna_port_current,antenna_resident
    scene=coupon_scene();project=tmp_path/'copy.aedt';project.write_bytes(b'owned-copy')
    original_profile=b'Matrix Solve\nStatus: Normal Completion\n'
    state={'kind':'plane2','edits':[],'current_calls':0,'profiles':0}
    def edit(args):
        if args[1][3]=='1W':kind='port'
        elif args[2][3]!='0V_per_meter':kind='plane1'
        else:kind='plane2'
        state['kind']=kind;state['edits'].append(kind)
    def saved(*args):
        if args[2]!=state['kind']:raise ValueError('not selected')
        return dict(native_source_entries=[{'Magnitude':r[3]} for r in trace.source_arguments(state['kind'],spec())[1:]],
                    actual_wave_vectors=spec()['waves'],port_boundary={'name':'P1'})
    def profile(hfss,path):
        state['profiles']+=1
        value=b'changed' if failure=='profile' or failure=='restore' and state['profiles']>1 else original_profile
        path.write_bytes(value);return value
    app=SimpleNamespace(design_list=['HFSSDesign1','MC_TraceRank'],design_name='MC_TraceRank',
        desktop_class=SimpleNamespace(aedt_process_id=123,port=4321),oproject=SimpleNamespace(GetName=lambda:'owned'),
        osolution=SimpleNamespace(EditSources=edit,ListVariations=lambda _:['']),save_project=lambda:True,
        oeditor=SimpleNamespace(GetModelUnits=lambda:'mm'))
    def factory(**kw):
        assert kw['new_desktop'] is False and kw['aedt_process_id']==123 and kw['port']==4321
        if failure=='foreign_pid':return SimpleNamespace(desktop_class=SimpleNamespace(aedt_process_id=456,port=4321))
        return app
    def no_analyze(*a,**kw):raise AssertionError('Extraction must never Analyze')
    app.analyze_setup=no_analyze
    monkeypatch.setattr(trace.antenna_isolation,'solve',no_analyze)
    monkeypatch.setattr(trace,'physical_snapshot',lambda *a:{'same':'physics'})
    monkeypatch.setattr(trace,'saved_setup',lambda *a:{'readback':'existing'})
    monkeypatch.setattr(trace,'source_profile',profile)
    monkeypatch.setattr(trace,'saved_source',saved)
    monkeypatch.setattr(antenna_resident,'capture_project_definition',
        lambda h,p,o: (o.write_bytes(b'owned'),dict(artifact={'path':str(o)}))[1])
    def voltage(*a,**kw):
        root=a[3];root.mkdir();path=root/'auxiliary-trace.yaml'
        result=dict(native_files=[],schema=trace.VOLTAGE_SCHEMA,source_context=kw['source_context'],solution=a[2])
        path.write_bytes(document_bytes(result));result['native_files'].append(str(path));return result
    monkeypatch.setattr(trace,'sample',voltage)
    def current(*a,**kw):
        state['current_calls']+=1
        if failure=='current_export':raise ValueError('Native export failed')
        assert kw['source_context']['source_kind']==state['kind']
        assert kw['source_context']['fresh_solve_performed'] is False
        root=a[6];root.mkdir();path=root/'source-neutral-current.yaml'
        result={'schema':trace.CURRENT_SCHEMA,'native_files':[],'source_context':kw['source_context'],
            'solution':kw['source_context']['solution']}
        path.write_bytes(document_bytes(result));result['native_files'].append(str(path))
        return result
    monkeypatch.setattr(antenna_port_current,'export_source_neutral',current)
    backend=SimpleNamespace(write_json_create_once=lambda p,v:p.write_bytes(document_bytes(v)),
        solver_error_message_snapshot=lambda h:[],solver_message_delta=lambda a,b:[])
    operation=dict(schema='metaclaw.hfss-retained-terminal-extraction/1',analysis_owner_run_id='previous',
        analysis_owner_native_root=str(tmp_path),source_design='MC_TraceRank',solution='study_design : LastAdaptive',
        samples_per_axis=[16,32],current_contour=dict(normal_half_span_m=25e-6,width_margin_m=10e-6,samples_per_axis=[16,32,64]))
    prior=dict(schema='metaclaw.hfss-auxiliary-trace-rank/2',status='completed',original_preservation_verified=True,
        three_native_excitation_fields_observed=True,same_target_solution_for_all_three_states=True,auxiliary_analyze_calls=1,
        solve=dict(profile_path=str(tmp_path/'previous.prof'),fresh_profile={'new_matrix_solve_and_field_recovery':True}),
        source_controls=spec(),physical_readback={'same':'physics'})
    owner=dict(run_id='previous',plan={'run_id':'previous'},success=True,
        release_desktop=dict(success=True,owned_processes_exit_verified=True))
    if failure=='owner':owner['run_id']='foreign'
    kwargs=dict(operation=operation,prior_record=prior,prior_profile=original_profile,prior_report=owner,
        backend=backend,hfss_factory=factory,built=dict(open_region_boundaries=[dict(readback_verified=True,
            region_bounding_box=[-10,-10,-10,10,10,10],region_object_name='Region')],node_object_map={}))
    simir={'metadata':{'canonical_design':{'request':dict(scene=scene,candidate={'conductor_ids':[]})}}}
    if failure=='owner':
        with pytest.raises(ValueError,match='owner report'):trace.extract_saved_terminals(app,simir,project,tmp_path/'out',**kwargs)
        assert not state['edits'];return
    result=trace.extract_saved_terminals(app,simir,project,tmp_path/'out',**kwargs)
    assert result['analyze_calls']==0 and result['auxiliary_fresh_solve_performed'] is False
    assert result['status']==('completed' if failure=='none' else 'failed')
    if failure=='none':
        assert state['edits']==['port','plane1','plane2','plane2'] and state['current_calls']==3
        assert result['preservation_verified'] is True
        assert all(s['current']['schema']==trace.CURRENT_REFERENCE_SCHEMA for s in result['source_states'].values())
        assert all(s['current']['artifact']['path'] in result['files'] for s in result['source_states'].values())
        assert all(s['voltage']['schema']==trace.VOLTAGE_REFERENCE_SCHEMA for s in result['source_states'].values())
        assert all(s['voltage']['artifact']['path'] in result['files'] for s in result['source_states'].values())
    if failure=='current_export':assert state['edits']==['port','plane2'] and result['preservation_verified'] is True
    if failure in ('foreign_pid','profile'):assert not state['edits']
    assert state['kind']=='plane2'


@pytest.mark.parametrize('names,requested',[
    (['HFSSDesign1','MC_TraceRank','unrelated'],'MC_TraceRank'),
    (['HFSSDesign1','MC_TraceRank','MC_TraceRank'],'MC_TraceRank'),
    (['HFSSDesign1'],'MC_TraceRank'),(['MC_TraceRank'],'MC_TraceRank'),
    (['HFSSDesign1','MC_TraceRank'],'unrelated')])
def test_diagnostic_design_selection_rejects_missing_duplicate_and_unrelated(names,requested):
    with pytest.raises(ValueError):trace.diagnostic_model_tree(model_project(names),requested)


def test_physical_boundary_comparison_ignores_only_saved_line_locations():
    original={'name':'P1','line':12,'assignments':{'ID':'1','RenormImp':'50ohm'},
        'calls':[{'name':'Vector','line':13,'raw':'1,0,0'}]}
    duplicate=deepcopy(original);duplicate['line']=122;duplicate['calls'][0]['line']=123
    assert trace.physical_values(original)==trace.physical_values(duplicate)
    duplicate['assignments']['RenormImp']='51ohm'
    assert trace.physical_values(original)!=trace.physical_values(duplicate)


def native_source(kind='plane1'):
    def node(name,assignments=None,children=None,calls=None):
        return dict(name=name,assignments=assignments or {},children=children or [],calls=calls or [])
    entries=[];waves=[]
    for index,source in enumerate(spec()['waves'],1):
        wave=dict(BoundType='Plane Incident Wave',ID=str(index+7),IsCartesian='true',IsPropagating='true',
            IsEvanescent='false',IsEllipticallyPolarized='false')
        for i,axis in enumerate('XYZ'):
            wave.update({'Eo'+axis:str(source['polarization'][i]),'k'+axis:str(source['propagation_vector'][i]),'Origin'+axis:'0mm'})
        waves.append(node('MC_TracePlane'+str(index),wave))
    for id_,mag in [('1','1W' if kind=='port' else '0W')]+[
        (str(i+7),'10000V_per_meter' if kind=='plane'+str(i) else '0V_per_meter') for i in (1,2)]:
        entries.append(dict(name='SourceEntry',raw=f"ID={id_},Index=0,Terminal=false,Terminated=false,Magnitude='{mag}',Phase='0deg'"))
    return node('model',children=[node('BoundarySetup',children=[node('Boundaries',children=[
        node('P1',{'ID':'1','BoundType':'Lumped Port'}),*waves])]),
        node('Solutions',dict(FieldType='TotalFields',IncludePortPostProcessing='false',UseSpecifiedIncidentPower='false'),calls=entries)])


@pytest.mark.parametrize('kind',['port','plane1','plane2'])
def test_saved_source_requires_native_total_fields_and_actual_vectors(tmp_path,monkeypatch,kind):
    model=native_source(kind);path=tmp_path/'native.aedt';path.write_bytes(b'fixture')
    monkeypatch.setattr(trace,'diagnostic_model_tree',lambda *_:model)
    actual=trace.saved_source(path,'MC_TraceRank',kind,spec())
    assert actual['actual_wave_vectors'][0]['polarization']==spec()['waves'][0]['polarization']
    assert actual['field_type']=='TotalFields'
    assert trace.source_arguments(kind,spec())[0][1]=='TotalFields'


@pytest.mark.parametrize('defect',['origin','polarization','propagation','type','scattered','port','override','units'])
def test_saved_source_rejects_wrong_native_source(tmp_path,monkeypatch,defect):
    model=native_source();wave=model['children'][0]['children'][0]['children'][1]['assignments']
    solution=model['children'][1]
    if defect=='origin':wave['OriginX']='1mm'
    elif defect=='polarization':wave['EoY']='0'
    elif defect=='propagation':wave['kZ']='1'
    elif defect=='type':wave['IsPropagating']='false'
    elif defect=='scattered':solution['assignments']['FieldType']='ScatteredFields'
    elif defect=='override':solution['assignments']['UseSpecifiedIncidentPower']='true'
    elif defect=='port':solution['calls'][0]['raw']=solution['calls'][0]['raw'].replace("'0W'","'1W'")
    else:solution['calls'][1]['raw']=solution['calls'][1]['raw'].replace("'10000V_per_meter'","'10000'")
    monkeypatch.setattr(trace,'diagnostic_model_tree',lambda *_:model)
    path=tmp_path/'native.aedt';path.write_bytes(b'fixture')
    with pytest.raises(ValueError):trace.saved_source(path,'MC_TraceRank','plane1',spec())


def test_actual_centerline_complex_voltage_normalizes_without_s_or_incident_power(tmp_path,monkeypatch):
    scene=coupon_scene();observed=[];field=2+3j
    def sample_vector(calc,points,rf,root,label):
        observed.append((label,deepcopy(points)))
        return {0:[field]*len(points),1:[.01*field]*len(points),2:[3*field]*len(points)},[]
    monkeypatch.setattr(trace.antenna_port_fields,'sample_vector',sample_vector)
    backend=SimpleNamespace(write_json_create_once=lambda p,v:require_yaml_path(p).write_bytes(document_bytes(v)))
    hfss=SimpleNamespace(odesign=SimpleNamespace(GetModule=lambda _:None))
    result=trace.sample(hfss,scene,'study_design : LastAdaptive',tmp_path/'trace',[16,32],backend)
    length=scene['ports'][0]['integration_line_m'][1][0]-scene['ports'][0]['integration_line_m'][0][0]
    row=result['quadratures'][-1]
    assert complex(*row['integration_line_voltage_ri'])==pytest.approx(length*field)
    assert complex(*row['electric_field_over_complex_voltage_ri_per_m']['0'][0])==pytest.approx(1/length)
    assert result['modal_voltage_from_s'] is None and result['incident_power_normalization'] is None
    assert all(p[1]==0 for label,points in observed if label.startswith('line') for p in points)
    same=trace.compare(result,deepcopy(result));assert same['automatic_source_equivalence_decision'] is None
    assert same['comparisons'][-1]['driven_trace_relative_change']==0
    changed=deepcopy(result);changed['quadratures'][-1]['electric_field_over_complex_voltage_ri_per_m']['1'][0][0]+=5
    assert trace.compare(result,changed)['comparisons'][-1]['transverse_trace_change_over_driven_scale']>0
    changed['quadratures'].pop()
    with pytest.raises(ValueError,match='rosters'):trace.compare(result,changed)


@pytest.mark.parametrize('key,value',[('polarization',[1,1,0]),('propagation_vector',[math.sqrt(.5),math.sqrt(.5),0]),
    ('amplitude_v_m',0),('samples_per_axis',[32,16])])
def test_auxiliary_source_controls_fail_closed(key,value):
    value_spec=spec()
    if key=='samples_per_axis':value_spec[key]=value
    else:value_spec['waves'][0][key]=value
    with pytest.raises(ValueError):trace.controls(value_spec)


def test_compiler_requires_retained_owned_scope_for_auxiliary_source():
    from simulation.simir.antenna_scene import build_antenna_scene
    request=dict(scene=coupon_scene(),candidate={'id':'coupon','conductor_ids':[]},
        hfss_numerics={'conductor_model':'surface_impedance','execution_policy':'isolated_readonly_dso_v1',
            'trace_rank_diagnostic':spec()})
    with pytest.raises(ValueError):build_antenna_scene(request,created_at='2026-10-09T13:30:00.000-07:00')
    request['hfss_numerics']['retained_export']={'action':'reopen_existing_solution_only',
        'source_run_root':str(Path('tmp/owned-original').resolve())}
    assert build_antenna_scene(request,created_at='2026-10-09T13:30:00.000-07:00')['simir']


@pytest.mark.parametrize('failure',['none','fresh_error','changed_source','solve_failure','plane_failure','sweep_failure'])
def test_auxiliary_lifecycle_has_one_owned_target_solve_and_preserves_original(tmp_path,monkeypatch,failure):
    calls=[];state={'solve':False,'profile_reads':0};project=tmp_path/'copy.aedt';project.write_bytes(b'owned')
    setup=SimpleNamespace(props={'MeshLink':{}},auto_update=True,update=lambda:True,
        delete_sweep=lambda name: calls.append(('delete_sweep',name)) or True,
        add_mesh_link=lambda *args,**kwargs:calls.append(('mesh_link',args,kwargs)) or True)
    def profile(name,variation,output_file):
        state['profile_reads']+=1
        Path(output_file).write_bytes(b'changed' if failure=='changed_source' and state['profile_reads']==2 else b'original')
        return output_file
    def plane_wave(**kw):
        assert kw['assignment']==[]
        if failure=='plane_failure':raise TypeError('native plane failure')
        return SimpleNamespace(name=kw['name'])
    def sweeps():return [] if state.get('sweep_deleted') else ['DesignSweep']
    def delete_sweep(*args):
        calls.append(('native_delete_sweep',args))
        if failure=='sweep_failure':raise TypeError('native sweep failure')
        state['sweep_deleted']=True
    def app(design):
        obj=SimpleNamespace(design_name=design,design_list=['HFSSDesign1'],
            desktop_class=SimpleNamespace(aedt_process_id=123,port=4321),
            oproject=SimpleNamespace(GetName=lambda:'owned-copy'),export_profile=profile,
            plane_wave=plane_wave,get_setup=lambda _:setup,
            oanalysis=SimpleNamespace(GetSweeps=lambda _:sweeps(),DeleteSweep=delete_sweep),
            save_project=lambda:True,osolution=SimpleNamespace(EditSources=lambda args:calls.append(('source',args)),
                GetAllSources=lambda:['P1','MC_TracePlane'],GetAllSourceMagnitudes=lambda:['0W','10000V_per_meter'],
                GetAllSourcePhases=lambda:['0deg','0deg']))
        def duplicate(name,save_after_duplicate):obj.design_name=name;return True
        obj.duplicate_design=duplicate;return obj
    def factory(**kw):
        assert kw['aedt_process_id']==123 and kw['port']==4321 and kw['new_desktop'] is False
        calls.append(('owned_wrapper',kw['design']));return app(kw['design'])
    def solve(hfss,setup,root,**kwargs):
        calls.append(('analyze',hfss.design_name));state['solve']=True
        assert kwargs['require_fresh_profile'] is True
        if failure=='solve_failure':raise ValueError('fresh native profile rejected')
        (root/'actual-target.prof').write_text('Actual RHS count: 2\n')
        return {'profile_path':str(root/'actual-target.prof')}
    backend=SimpleNamespace(write_json_create_once=lambda p,v:require_yaml_path(p).write_bytes(document_bytes(v)),
        solver_error_message_snapshot=lambda hfss:['actual native error'] if state['solve'] and failure=='fresh_error' else [],
        solver_message_delta=lambda a,b:[v for v in b if v not in a])
    monkeypatch.setattr(trace,'physical_snapshot',lambda *_:{'actual_geometry':'unchanged'})
    monkeypatch.setattr(trace,'diagnostic_model_tree',lambda *_:{'children':[{'name':'Solutions',
        'assignments':{'FieldType':'NoIncidentWave'}}]})
    monkeypatch.setattr(trace,'saved_setup',lambda *_:{'native_setup':'fixed imported mesh'})
    monkeypatch.setattr(trace,'saved_source',lambda *_:{'actual_source':'checked'})
    monkeypatch.setattr(trace.antenna_isolation,'solve',solve)
    monkeypatch.setattr(trace.antenna_isolation,'mesh_statistics',lambda h,s,p:{'path':str(p)})
    monkeypatch.setattr(trace,'mesh_counts',lambda *_:{'total_mesh_elements':123})
    monkeypatch.setattr(trace,'off_port_sample',lambda *a,**k:{'native_files':[]})
    monkeypatch.setattr(trace,'off_port_compare',lambda *a,**k:{'exact_cached_field_identity_rejected':True})
    monkeypatch.setattr(trace,'read_s',lambda *a,**k:{'native_files':[],'s11_ri':[.3,.1]})
    monkeypatch.setattr(trace,'historical_reference',lambda *a,**k:{'native_files':[]})
    monkeypatch.setattr(trace,'historical_reproduction',lambda *a,**k:{'complex_s11_absolute_difference':0})
    monkeypatch.setattr(trace,'reproduction',lambda *a,**k:{'complex_s11_absolute_difference':0})
    monkeypatch.setattr(trace,'sample',lambda *a,**k:{'native_files':[],
        'quadratures':[{'integration_line_voltage_ri':[1,0]}]})
    monkeypatch.setattr(trace,'compare',lambda *a:{'automatic_source_equivalence_decision':None})
    simir={'metadata':{'canonical_design':{'request':{'scene':coupon_scene(),
        'hfss_numerics':{'trace_rank_diagnostic':spec()}}}}}
    result=trace.run(app('HFSSDesign1'),simir,project,tmp_path/'exports',backend=backend,hfss_factory=factory,bound_runtime={})
    assert result['status']==('completed' if failure=='none' else 'failed')
    early=failure in ('plane_failure','sweep_failure')
    assert [c for c in calls if c[0]=='analyze']==([] if early else [('analyze','MC_TraceRank')])
    assert result['auxiliary_analyze_calls_attempted']==(0 if early else 1) and result['primary_fresh_solve_performed'] is False
    assert result['production_timing_eligible'] is False
    if failure=='none':
        assert result['inter_state_analyze_calls']==0 and result['original_source_profile_unchanged']
        assert len([c for c in calls if c[0]=='source'])==3
    if failure=='solve_failure':assert result['auxiliary_analyze_calls']==0
    if early:
        assert result['error']['stage']==('plane_wave_1' if failure=='plane_failure' else 'delete_target_sweep')
        assert 'TypeError' in result['error']['traceback']
        assert result['original_preservation_verified'] is True
    assert not [c for c in calls if c[0]=='delete_sweep']
    assert (tmp_path/'exports/trace-rank.yaml').is_file()


def test_installed_pyaedt_lazy_sweep_delete_reproduces_failure_without_native_session():
    from ansys.aedt.core.modules.solve_setup import SetupHFSS
    deletion=SetupHFSS.delete_sweep.__wrapped__
    copied_setup=SimpleNamespace(_sweeps=None,get_sweep_names=lambda:['DesignSweep'])
    with pytest.raises(TypeError,match='NoneType.*not iterable'):
        deletion(copied_setup,'DesignSweep')


def test_installed_plane_wave_empty_assignment_matches_default_without_native_session():
    from ansys.aedt.core import Hfss
    from ansys.aedt.core.modeler.cad.primitives import GeometryModeler
    convert=GeometryModeler.convert_to_selections.__wrapped__
    captured=[]
    modeler=SimpleNamespace(_pos_with_arg=lambda v:tuple(v),model_objects=[],
        convert_to_selections=lambda value,flag:convert(SimpleNamespace(),value,flag))
    app=SimpleNamespace(modeler=modeler,_get_unique_source_name=lambda name,_:name,
        _create_boundary=lambda name,props,kind:captured.append((name,props,kind)) or props)
    for assignment in (None,[]):
        result=Hfss.plane_wave.__wrapped__(app,assignment=assignment,vector_format='Cartesian',
            origin=['0m']*3,polarization=[1.,0.,0.],propagation_vector=[0.,0.,-1.],name='probe')
        assert result['Objects']==result['Faces']==[]
    assert captured[0]==captured[1]


@pytest.mark.parametrize('after',[None,[],['DesignSweep'],['Other']])
def test_native_sweep_deletion_requires_empty_observed_roster(after):
    reads=iter([['DesignSweep'],after]);calls=[]
    app=SimpleNamespace(oanalysis=SimpleNamespace(GetSweeps=lambda _:next(reads),
        DeleteSweep=lambda *args:calls.append(args)))
    if after: 
        with pytest.raises(ValueError,match='remains'):trace.delete_diagnostic_sweep(app)
    else:
        result=trace.delete_diagnostic_sweep(app)
        assert result['before']==['DesignSweep'] and result['after']==after
    assert calls==[('study_design','DesignSweep')]


def test_off_port_control_rejects_cached_fields_and_reports_distinct_spatial_pattern(tmp_path,monkeypatch):
    from simulation.adapters.hfss_construction import antenna_port_current
    calls=[]
    def scalar(calc,**kwargs):
        calls.append((kwargs['quantity'],kwargs['component'],kwargs['sample']))
        return [complex(i+1,kwargs['component']+1) for i in range(len(kwargs['sample']))],[]
    monkeypatch.setattr(antenna_port_current,'sample_complex',scalar)
    app=SimpleNamespace(oeditor=SimpleNamespace(GetModelUnits=lambda:'mm'),
        modeler={'Region':SimpleNamespace(bounding_box=[-7,-7,-5,7,7,5.3])},
        odesign=SimpleNamespace(GetModule=lambda _:None))
    backend=SimpleNamespace(write_json_create_once=lambda p,v:require_yaml_path(p).write_bytes(document_bytes(v)))
    port=trace.off_port_sample(app,coupon_scene(),tmp_path/'port',backend)
    assert len(calls)==6 and {r[0] for r in calls}=={'E','H'}
    for p in port['points_m']:
        assert abs(p[0])>.002 or abs(p[1])>.002 or p[2]<0 or p[2]>.000218
    with pytest.raises(ValueError,match='unchanged'):trace.off_port_compare(port,deepcopy(port),1+2j,1+2j)
    plane=deepcopy(port);plane['field_vectors_ri']['E']['0'][0][0]+=20
    comparison=trace.off_port_compare(port,plane,1+2j,1+2j)
    assert comparison['fields']['E']['voltage_normalized_relative_change']>1
    assert comparison['fields']['H']['voltage_normalized_relative_change']==0


def test_native_mesh_counts_are_observations_not_connectivity_proof(tmp_path):
    path=tmp_path/'native.ms';path.write_text('HFSS Mesh Statistics\nTotal number of mesh elements: 19\n'
        ' conductor_0 | 4 | 0.1 | 2 |\n Region | 15 | 0.2 | 3 |\n')
    result=trace.mesh_counts(path)
    assert result['total_mesh_elements']==19 and result['per_object_tetrahedra']=={'conductor_0':4,'Region':15}
    assert result['connectivity_identity_verified'] is False
    path.write_text('unsupported native statistics')
    assert trace.mesh_counts(path)['total_mesh_elements'] is None


@pytest.mark.parametrize('defect',['none','source_resolve','port_adapt','extra_pass','wrong_source','sweep'])
def test_saved_native_mesh_link_requires_one_pass_without_source_or_port_adaptation(tmp_path,monkeypatch,defect):
    link=dict(ImportMesh='true',Project='This Project*',Design='HFSSDesign1',
        Soln='study_design : LastAdaptive',ForceSourceToSolve='false',PreservePartnerSoln='true',
        ApplyMeshOp='false',AdaptPort='false')
    props=dict(MaximumPasses='1',MinimumPasses='1',MinimumConvergedPasses='1',Frequency='60GHz')
    if defect=='source_resolve':link['ForceSourceToSolve']='true'
    elif defect=='port_adapt':link['AdaptPort']='true'
    elif defect=='extra_pass':props['MaximumPasses']='2'
    elif defect=='wrong_source':link['Design']='other'
    def node(name,attributes,children):return dict(name=name,assignments=attributes,children=children)
    setup=node('study_design',props,[node('MeshLink',link,[]),node('Sweeps',{},[node('unexpected',{},[])] if defect=='sweep' else [])])
    model=node('model',{},[node('AnalysisSetup',{},[node('SolveSetups',{},[setup])])])
    monkeypatch.setattr(trace,'diagnostic_model_tree',lambda *_:model)
    path=tmp_path/'native.aedt';path.write_bytes(b'fixture')
    if defect=='none':assert trace.saved_setup(path,'MC_TraceRank','HFSSDesign1')['verified']
    else:
        with pytest.raises(ValueError):trace.saved_setup(path,'MC_TraceRank','HFSSDesign1')


def test_historical_raw_aperture_and_complex_s_reproduction(tmp_path):
    from simulation.adapters.hfss_construction import data_protocol
    from simulation.adapters.hfss_construction.antenna_recovery import PREFIX
    from metaclaw_core import yaml_io
    scene=coupon_scene();members={PREFIX+'reference/antenna-complex-rf.yaml':yaml_io.dumps({
        's11':[[.3,.1]],'solution':'study_design : DesignSweep'}).encode()}
    for n in (16,32):
        points,axis,width,delta=trace.antenna_port_fields.points(scene['ports'][0],n)
        for component in range(3):
            for part,value in [('Real',2+component),('Imag',3+component)]:
                members[PREFIX+f'reference/E{component}-{part}-{n}.fld']=('\n'.join(
                    ' '.join(map(str,p))+' '+str(value) for p in points)+'\n').encode()
    backend=SimpleNamespace(retained_bound_member=lambda bound,name:(name,members[name]))
    bound={'manifest':{'files':{k:{} for k in members}}}
    original=trace.historical_reference(bound,scene,tmp_path/'original',[16,32],backend)
    current=deepcopy(original);current_s={'s11_ri':[.3,.1]}
    comparison=trace.historical_reproduction(original,current,current_s)
    assert comparison['complex_s11_absolute_difference']==0
    assert all(v==0 for v in comparison['raw_trace_changes_over_historical_driven_scale'].values())
    current['quadratures'][-1]['electric_field_ri_v_m']['1'][0][0]+=.1
    current_s['s11_ri'][1]+=.001
    comparison=trace.historical_reproduction(original,current,current_s)
    assert comparison['complex_s11_absolute_difference']==pytest.approx(.001)
    assert comparison['raw_trace_changes_over_historical_driven_scale']['1']>0
    assert original['original_integration_line_samples_available'] is False


def test_near_cancelling_actual_line_voltage_is_rejected(tmp_path,monkeypatch):
    def vector(calc,points,rf,root,label):
        values=[1+0j if i%2 else -1+0j for i in range(len(points))]
        return {0:values,1:[0j]*len(points),2:[0j]*len(points)},[]
    monkeypatch.setattr(trace.antenna_port_fields,'sample_vector',vector)
    app=SimpleNamespace(odesign=SimpleNamespace(GetModule=lambda _:None))
    with pytest.raises(ValueError,match='ill-conditioned'):
        trace.sample(app,coupon_scene(),'study_design : LastAdaptive',tmp_path/'cancel',[16,32],None)


def test_third_wave_must_supply_a_different_angle_and_polarization():
    value=spec();value['waves'][1]=deepcopy(value['waves'][0])
    with pytest.raises(ValueError,match='differ'):trace.controls(value)


@pytest.mark.parametrize('port',['P1','P1:1'])
def test_reproduction_s_uses_the_actual_native_source_name(tmp_path,port):
    expected=f'S({port},{port})';calls=[]
    data=SimpleNamespace(units_sweeps={'Freq':'GHz'},units_data={expected:''},
        export_data_to_csv=lambda path:Path(path).write_text('Freq [GHz],S real,S imag\n60,.3,.1\n')>0)
    def expression(name,**kwargs):
        assert name==expected
        return [[60],[.3 if kwargs['formula']=='real' else .1]]
    data.get_expression_data=expression
    def get(**kwargs):calls.append(kwargs);assert kwargs['expressions']==[expected];return data
    hfss=SimpleNamespace(osolution=SimpleNamespace(GetAllSources=lambda:[port,'MC_TracePlane1','MC_TracePlane2']),
        post=SimpleNamespace(get_solution_data=get))
    backend=SimpleNamespace(write_json_create_once=lambda p,v:require_yaml_path(p).write_bytes(document_bytes(v)))
    actual=trace.read_s(hfss,'study_design : LastAdaptive',tmp_path,'target',backend)
    assert actual['expression']==expected and actual['s11_ri']==[.3,.1]
    hfss.osolution.GetAllSources=lambda:['P1','P1:1']
    with pytest.raises(ValueError,match='unambiguous'):trace.read_s(hfss,'unused',tmp_path,'bad',backend)
