"""Owned fixed-mesh algebraic controls; no synthetic scientific qualification."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from simulation.adapters.hfss_construction import antenna_algebraic_diagnostic as algebraic
from simulation.adapters.hfss_construction.data_protocol import require_yaml_path,document_bytes


def mesh_payload(coordinate='0'):
    return ('$begin Drawing_1\nElements(4,1,4,3,3,3,4,1,2,3,4)\n'
        'Nodes('+coordinate+',0,0,1,0,0,0,1,0,0,0,1)\n$end Drawing_1\n').encode()


def test_complete_mesh_identity_compares_coordinates_and_connectivity_not_counts(tmp_path):
    a=tmp_path/'a.aedtplt';b=tmp_path/'b.aedtplt';a.write_bytes(mesh_payload());b.write_bytes(mesh_payload())
    assert algebraic.complete_mesh_identity(a,b)['counts_alone_used'] is False
    b.write_bytes(mesh_payload('0.000001'))
    with pytest.raises(ValueError,match='records changed'):algebraic.complete_mesh_identity(a,b)
    b.write_bytes(mesh_payload().replace(b'1,2,3,4)',b'1,3,2,4)'))
    with pytest.raises(ValueError,match='records changed'):algebraic.complete_mesh_identity(a,b)
    b.write_bytes(mesh_payload().replace(b'Nodes(',b'Unknown('))
    with pytest.raises(ValueError,match='Incomplete|records changed'):algebraic.complete_mesh_identity(a,b)


@pytest.mark.parametrize('values',[[1e-6],[1e-8,1e-6],[1e-6,1e-6],[True,1e-8],[float('nan'),1e-8],[.2,1e-6]])
def test_controls_reject_invalid_or_untightened_residuals(values):
    with pytest.raises(ValueError):algebraic.controls({'iterative_residuals':values})


def test_requested_residual_is_not_native_achieved_residual():
    row=algebraic.profile_algebraic('Matrix Solve  00:00:01 Type: DCS, Cores:4\nRequested relative residual:1e-8\n')
    assert row['direct_DCS_observed'] and row['achieved_relative_residual'] is None
    row=algebraic.profile_algebraic('Matrix Solve  00:00:01 Type: UnknownCode, Cores:4\n')
    assert not row['explicit_iterative_type_observed'] and not row['direct_DCS_observed']


def test_saved_setup_changes_only_algebraic_controls_and_fixed_mesh_passes():
    before={'assignments':{'Frequency':'60GHz','DrivenSolverType':'Direct Solver','MaximumPasses':'12',
        'MinimumPasses':'2','MinimumConvergedPasses':'2','PortAccuracy':'2','BasisOrder':'1'},'children':[]}
    after=deepcopy(before)
    after['assignments'].update(DrivenSolverType='Iterative Solver',IterativeResidual='1e-8',
        MaximumPasses='1',MinimumPasses='1',MinimumConvergedPasses='1')
    choice={'solver':'iterative','residual':1e-8}
    assert algebraic.verify_setup(before,after,choice)['verified']
    after['assignments']['PortAccuracy']='1'
    with pytest.raises(ValueError,match='outside declared'):algebraic.verify_setup(before,after,choice)


@pytest.mark.parametrize('reuse',[False,True])
@pytest.mark.parametrize('failure',['none','mesh_lost','mesh_changed','fallback','unknown_solver','direct_unknown','source_changed'])
def test_owned_algebraic_lifecycle_preserves_original_and_requires_actual_mesh(tmp_path,monkeypatch,failure,reuse):
    original=tmp_path/'original.aedt';original.write_bytes(b'original')
    project=tmp_path/'owned.aedt';project.write_bytes(b'owned')
    state={'mesh':True,'fields':True,'solves':0};calls=[]
    setup=SimpleNamespace(name='study_design',auto_update=True,props={'DrivenSolverType':'Direct Solver',
        'MaximumPasses':12,'MinimumPasses':2,'MinimumConvergedPasses':2,'Frequency':'60GHz','PortAccuracy':2,'BasisOrder':1})
    def update():
        if failure=='mesh_lost':state['mesh']=False
        return True
    setup.update=update
    def clear(*args):
        assert args==(['All'],False,False,False);state['fields']=False
    def profile(name,variation,output_file):
        kind='UnknownCode' if failure=='direct_unknown' else 'DCS'
        Path(output_file).write_text('Matrix Solve  00:00:01 Type: '+kind+', Matrix size:1\n'
            'Status: Normal Completion\n');return output_file
    def convergence(name,variations,output_file):
        assert name=='study_design';Path(output_file).write_text('native adaptive data');return output_file
    app=SimpleNamespace(design_name='HFSSDesign1',save_project=lambda:True,
        export_profile=profile,export_convergence=convergence,
        odesign=SimpleNamespace(GetNominalVariation=lambda:'',DeleteFieldVariation=clear),
        osolution=SimpleNamespace(HasMesh=lambda *a:int(state['mesh']),HasFields=lambda *a:int(state['fields']),HasMatrixData=lambda *a:1))
    def snapshot(*a):return {'fixed':'physical'}
    def saved(*a):return {'assignments':{k:str(v) for k,v in setup.props.items()},'children':[]}
    def export_mesh(hfss,path,backend):
        path.mkdir(exist_ok=False);p=path/'complete-volume-mesh.aedtplt'
        p.write_bytes(mesh_payload('1e-6' if failure=='mesh_changed' and state['solves'] else '0'))
        return {'path':str(p),'native_files':[str(p)]}
    def solve(hfss,target,folder,**kw):
        assert kw['require_fresh_profile'] is True and kw['fresh_project'] is False
        assert not state['fields'];state['solves']+=1;state['fields']=True
        calls.append(('Analyze',target.props['DrivenSolverType'],target.props.get('IterativeResidual')))
        kind=('UnknownCode' if failure=='direct_unknown' else 'DCS' if (not reuse and state['solves']==1) or failure=='fallback'
            else 'UnknownCode' if failure=='unknown_solver' else 'DCS4-L2')
        p=folder/'fresh.prof';p.write_text('Matrix Solve  00:00:01 Type: '+kind+', Matrix size:1, Iterations:37\n'
            'Status: Normal Completion\n')
        if failure=='source_changed':original.write_bytes(b'changed')
        return {'profile_path':str(p)}
    def rf(h,s,name,binding,path,backend,**kwargs):
        assert binding=={'native_source_order':['P1:1']}
        raw=path.parent/'native.yaml';raw.write_text('native exports')
        result={'schema':'metaclaw.hfss-antenna-complex-rf/1','scene':doc['metadata']['canonical_design']['request']['scene'],
            'candidate':{},'frequencies_hz':[60e9],'native_frequencies_hz':[60e9],
            'solution':'study_design : DesignSweep','reference_ohm':50,'s11':[[.3,.1]],'impedance_ohm':[[90.,20.]],
            'power':{'schema':'metaclaw.hfss-antenna-power/1','frequencies_hz':[60e9],
                'solution':'study_design : DesignSweep','source_readback':{'incident_power_w':1.},
                'incident_power_w':[1.],'accepted_power_w':[.9],'radiated_power_w':[.8],
                'copper_loss_w':[.02],'dielectric_loss_w':[.08],
                'radiation_extraction_method':'closed_vacuum_box_sampled_complex_e_cross_h_v1',
                'closed_vacuum_flux':{'box':box},'native_files':[],'native_integrals':[]},
            'native_observation_path':str(raw)}
        backend.write_json_create_once(path,result);return result
    def capture(h,source,path):path.write_bytes(b'owned');return {'artifact':{'path':str(path)}}
    monkeypatch.setattr(algebraic.antenna_isolation,'selected',lambda _:True)
    monkeypatch.setattr(algebraic.antenna_isolation,'solve',solve)
    monkeypatch.setattr(algebraic.antenna_trace_rank,'physical_snapshot',snapshot)
    monkeypatch.setattr(algebraic,'saved_setup',saved)
    monkeypatch.setattr(algebraic,'export_complete_mesh',export_mesh)
    monkeypatch.setattr(algebraic.antenna_power,'verify',lambda *a,**k:{'source':{'incident_power_w':1.}})
    monkeypatch.setattr(algebraic.antenna_ports,'verify',lambda *a,**k:{'verified':True})
    monkeypatch.setattr(algebraic.antenna_rf,'export',rf)
    monkeypatch.setattr(algebraic.antenna_resident,'capture_project_definition',capture)
    box={'id':'half','bounds_m':[-.004,.004,-.004,.004,-.002,.002],'samples_per_axis':[64,128,256]}
    control=typed_control(original) if reuse else {'iterative_residuals':[1e-6,1e-8]}
    doc={'metadata':{'canonical_design':{'request':{'scene':{'frequencies_hz':[60e9]},'candidate':{},
        'hfss_numerics':{'algebraic_diagnostic':control,'radiation_flux_box':box}}}}}
    built={'node_object_map':{},'original_native_run_id':'original-native-owner',
        'retained_copy_lineage':{'create_only_copy_observed':True,'fresh_solve_performed':False,
        'original_native_run_id':'original-native-owner',
        'owned_copy_path':str(project),'original_project_path':str(original)}}
    backend=SimpleNamespace(write_json_create_once=lambda p,v:require_yaml_path(p).write_bytes(document_bytes(v)),
        solver_error_message_snapshot=lambda _:[],solver_message_delta=lambda a,b:[])
    record=algebraic.run(app,doc,built,setup,project,tmp_path/'results',{'native_source_order':['P1:1']},backend=backend)
    assert record['status']==('completed' if failure=='none' else 'failed')
    assert record['scientifically_qualified'] is False and record['algebraic_qualification_complete'] is False
    assert record['original_project_definition_unchanged']==(failure!='source_changed')
    if failure=='none':
        assert calls==([('Analyze','Iterative Solver',1e-8)] if reuse else
            [('Analyze','Direct Solver',None),('Analyze','Iterative Solver',1e-6),('Analyze','Iterative Solver',1e-8)])
        assert all(row['after_mesh_identity']['verified'] for row in record['results'])
        if reuse:
            assert record['retained_direct']['fresh_analyze_calls']==0
            assert record['results'][0]['difference_from_retained_direct']['complex_s11_absolute']==0
            assert record['results'][0]['native_algebraic']['achieved_relative_residual'] is None
    elif failure=='mesh_lost':assert not calls
    elif failure=='direct_unknown':assert len(calls)==(0 if reuse else 1)
    elif failure=='mesh_changed':assert len(calls)==1
    elif failure in ('fallback','unknown_solver'):assert len(calls)==(1 if reuse else 2)
    assert (tmp_path/'results/algebraic-diagnostic.yaml').is_file()


def typed_control(original):
    return {'schema':'metaclaw.hfss-retained-algebraic-control/1',
        'analysis_owner_run_id':'original-native-owner','analysis_owner_project_path':str(original.resolve()),
        'source_design':'HFSSDesign1','solution':'study_design : LastAdaptive',
        'iterative_residual':1e-8,'reuse_retained_direct':True,'maximum_fresh_analyze_calls':1}


@pytest.mark.parametrize('edit',[{'iterative_residual':True},{'iterative_residual':0.},
    {'iterative_residual':float('nan')},{'iterative_residual':.11},{'maximum_fresh_analyze_calls':2},
    {'maximum_fresh_analyze_calls':True},{'analysis_owner_run_id':''},{'analysis_owner_project_path':'relative.aedt'},
    {'source_design':'MC_TraceRank'},{'solution':'study_design : DesignSweep'},
    {'reuse_retained_direct':False},{'undeclared':True}])
def test_typed_single_control_rejects_scope_changes(tmp_path,edit):
    with pytest.raises(ValueError):algebraic.controls(typed_control(tmp_path/'original.aedt')|edit)


@pytest.mark.parametrize('task',['Matrix Solve  00:00:01 Type: DCS-L2, Iterations:37',
    'Solver DCS4-L2  00:00:01 Iterations:37',
    'Matrix Solve  00:00:01 Type: DCS4-L2, Matrix size:100\n  Iterations = 37'])
def test_documented_native_iterative_tokens_need_observed_completion_and_iterations(task):
    result=algebraic.profile_algebraic(task+'\nStatus: Normal Completion\n')
    assert result['actual_iterative_solve_observed'] and result['iteration_counts']==[37]
    assert result['achieved_relative_residual'] is None and not result['direct_DCS_observed']


@pytest.mark.parametrize('profile',[
    'Matrix Solve  00:00:01 Type: DCS-L2, Iterations:0\nStatus: Normal Completion',
    'Matrix Solve  00:00:01 Type: DCS-L2\nStatus: Normal Completion',
    'Matrix Solve  00:00:01 Type: DCS-L2, Iterations:4',
    'Matrix Solve  00:00:01 Type: DCS-L2, Iterations:4\nStatus: Normal Completion\nSwitch from Iterative Solver to Direct Solver',
    'Matrix Solve  00:00:01 Type: DCS-L2, Iterations:4\nStatus: Normal Completion\nIterative solver failed to converge',
    'Matrix Solve  00:00:01 Type: DCS-L2, Iterations:4\nMatrix Solve  00:00:01 Type:DCS\nStatus: Normal Completion',
    'Matrix Solve  00:00:01 Type: DCS-L3, Iterations:4\nStatus: Normal Completion',
    'Matrix Solve  00:00:01 Type: UnknownCode, Iterations:4\nStatus: Normal Completion'])
def test_profile_never_admits_unobserved_or_ambiguous_iterative_route(profile):
    assert algebraic.profile_algebraic(profile)['actual_iterative_solve_observed'] is False


@pytest.mark.parametrize('failure',['none','wrong_owner','old_result','different_scene','missing_copper',
    'different_source','different_flux','missing_native','different_frequency'])
def test_current_copy_baseline_reuse_has_no_direct_solve_or_duplicate_extraction(tmp_path,monkeypatch,failure):
    root=tmp_path/'algebraic-diagnostic';root.mkdir()
    box={'id':'half','bounds_m':[-.004,.004,-.004,.004,-.002,.002],'samples_per_axis':[64,128,256]}
    request={'scene':{'frequencies_hz':[60e9]},'candidate':{},'hfss_numerics':{'radiation_flux_box':box}}
    simir={'metadata':{'canonical_design':{'request':request}}}
    source={'incident_power_w':1.,'verified':True}
    native=tmp_path/'native-observation.yaml';native.write_text('native readback')
    rf={'schema':'metaclaw.hfss-antenna-complex-rf/1','scene':request['scene'],'candidate':{},
        'frequencies_hz':[60e9],'native_frequencies_hz':[60e9],'solution':'study_design : DesignSweep',
        'reference_ohm':50,'s11':[[.3,.1]],'impedance_ohm':[[90.,20.]],'native_observation_path':str(native),
        'power':{'schema':'metaclaw.hfss-antenna-power/1','frequencies_hz':[60e9],
            'solution':'study_design : DesignSweep','source_readback':source,'incident_power_w':[1.],
            'accepted_power_w':[.9],'radiated_power_w':[.8],'copper_loss_w':[.02],'dielectric_loss_w':[.08],
            'radiation_extraction_method':'closed_vacuum_box_sampled_complex_e_cross_h_v1',
            'closed_vacuum_flux':{'box':box},'native_files':[],'native_integrals':[]}}
    if failure=='different_scene':rf['scene']={'frequencies_hz':[61e9]}
    if failure=='different_frequency':rf['native_frequencies_hz']=[61e9]
    if failure=='missing_copper':rf['power'].pop('copper_loss_w')
    if failure=='different_source':rf['power']['source_readback']={'incident_power_w':2.}
    if failure=='different_flux':rf['power']['closed_vacuum_flux']={'box':box|{'id':'different'}}
    if failure=='missing_native':rf['native_observation_path']=str(tmp_path/'absent.yaml')
    path=tmp_path/('old-answer.yaml' if failure=='old_result' else 'antenna-complex-rf.yaml')
    path.write_bytes(document_bytes(rf))
    retained={'schema':'metaclaw.hfss-current-copy-baseline/1','analysis_owner_run_id':
        'wrong' if failure=='wrong_owner' else 'original-owner','native_rf_path':str(path)}
    built={'original_native_run_id':'original-owner','node_object_map':{},
        'retained_copy_lineage':{'original_project_path':str(tmp_path/'original.aedt')}}
    def profile(h,path):
        raw=b'Matrix Solve  00:00:01 Type:DCS, Cores:4\nStatus: Normal Completion\n'
        path.write_bytes(raw);return raw
    def forbidden(*a,**k):pytest.fail('Retained current-copy outputs must not trigger Analyze or duplicate extraction')
    monkeypatch.setattr(algebraic.antenna_trace_rank,'source_profile',profile)
    monkeypatch.setattr(algebraic.antenna_resident,'solution_state',lambda *a:{'mesh':True,'fields':{'adaptive':True,'sweep':True}})
    monkeypatch.setattr(algebraic.antenna_power,'verify',lambda *a,**k:{'source':source})
    monkeypatch.setattr(algebraic.antenna_ports,'verify',lambda *a,**k:{'verified':True})
    monkeypatch.setattr(algebraic.antenna_rf,'export',forbidden)
    app=SimpleNamespace(odesign=SimpleNamespace(Analyze=forbidden))
    args=(app,simir,built,SimpleNamespace(name='study_design'),tmp_path/'owned.aedt',root,{},None,retained)
    if failure=='none':
        result=algebraic.retained_direct(*args)
        assert result['fresh_analyze_calls']==0 and result['existing_current_copy_extraction_reused']
        assert result['s11']==[[.3,.1]]
    else:
        with pytest.raises(ValueError):algebraic.retained_direct(*args)


def test_typed_control_uses_existing_canonical_compiler_route(tmp_path):
    from simulation.simir.antenna_scene import validate_hfss_numerics
    value={'conductor_model':'surface_impedance','execution_policy':'isolated_readonly_dso_v1',
        'retained_export':{'action':'reopen_existing_solution_only','source_run_root':str(tmp_path.resolve())},
        'radiation_flux_box':{'id':'half','bounds_m':[-.004,.004,-.004,.004,-.002,.002],
            'samples_per_axis':[64,128,256]},'algebraic_diagnostic':typed_control(tmp_path/'original.aedt')}
    assert validate_hfss_numerics(value)['algebraic_diagnostic']==value['algebraic_diagnostic']


def test_compiler_limits_algebraic_route_to_retained_owned_required_outputs():
    from simulation.simir.antenna_scene import validate_hfss_numerics
    base={'conductor_model':'volume','execution_policy':'isolated_readonly_dso_v1',
        'retained_export':{'action':'reopen_existing_solution_only','source_run_root':str(Path('tmp/original').resolve())},
        'radiation_flux_box':{'id':'box','bounds_m':[-.004,.004,-.004,.004,-.002,.002],
            'samples_per_axis':[64,128,256]},'algebraic_diagnostic':{'iterative_residuals':[1e-6,1e-8]}}
    assert validate_hfss_numerics(base)['algebraic_diagnostic']==base['algebraic_diagnostic']
    for key in ('retained_export','radiation_flux_box'):
        row=deepcopy(base);row.pop(key)
        with pytest.raises(ValueError):validate_hfss_numerics(row)
    for key in ('trace_rank_diagnostic','mesh_only_diagnostic','resident_fresh_repeats','complex_vector_probe'):
        with pytest.raises(ValueError):validate_hfss_numerics(base|{key:{}})


@pytest.mark.parametrize('export_fails,cleanup_fails',[(True,False),(True,True),(False,True)])
def test_complete_mesh_export_retains_primary_error_and_cleanup_receipt(tmp_path,monkeypatch,export_fails,cleanup_fails):
    import yaml
    from ansys.aedt.core.visualization.post import field_data
    class Plot:
        def __init__(self,*a,**kw):self.surfacePlotInstruction=['native-arguments']
    class Modeler:
        object_names=['Region']
        def __getitem__(self,key):return SimpleNamespace(object_type='Solid')
    def export(name,flag,path):
        if export_fails:raise RuntimeError('original export failure')
        Path(path).write_bytes(mesh_payload())
    def cleanup(names):
        if cleanup_fails:raise ValueError('secondary plot cleanup failure')
    module=SimpleNamespace(CreateFieldPlot=lambda *a:None,ExportFieldPlot=export,DeleteFieldPlot=cleanup)
    app=SimpleNamespace(modeler=Modeler(),odesign=SimpleNamespace(GetModule=lambda _:module),
        oeditor=SimpleNamespace(GetModelUnits=lambda:'mm'),post=SimpleNamespace(field_plot_names=[]))
    monkeypatch.setattr(field_data,'FieldPlot',Plot)
    def stats(h,name,path):path.write_text('stats');return {'path':str(path)}
    monkeypatch.setattr(algebraic.antenna_isolation,'mesh_statistics',stats)
    monkeypatch.setattr(algebraic,'mesh_statistics_rows',lambda _:{'Region':1})
    backend=SimpleNamespace(write_json_create_once=lambda p,v:require_yaml_path(p).write_bytes(document_bytes(v)))
    with pytest.raises(RuntimeError if export_fails else ValueError,
        match='original export failure' if export_fails else 'secondary plot cleanup failure'):
        algebraic.export_complete_mesh(app,tmp_path/'mesh',backend)
    record=yaml.safe_load((tmp_path/'mesh/complete-mesh.yaml').read_text())
    assert ('error' in record)==export_fails
    assert ('plot_cleanup_error' in record)==cleanup_fails
