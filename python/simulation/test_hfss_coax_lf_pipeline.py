"""No-launch LF consumer/serialization regressions; synthetic records are not native evidence."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import os
import subprocess
import sys
import tempfile
import pytest
from simulation.adapters.hfss_construction import coax_lf_expression as lf,coax_lf_fields as fields
from simulation.adapters.hfss_construction import coax_lf_run as run,coax_lf_resources as resources,quantities as q
from simulation.test_hfss_coax_lf_expression import source,native,definition,source_constructor,source_identity
from simulation.test_hfss_coax_saved_fields import native_database,FREQUENCIES


@pytest.fixture
def scratch():
    root=Path(__file__).parents[2]/'tmp';root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='coax-lf-pipeline-',dir=root)as directory:yield Path(directory)


def saved_text():
    fixture=json.loads((Path(__file__).parent/'tests/fixtures/coax-lf-v242-native-export-and-setup.json').read_text())['sections']
    return '\n'.join(["$begin 'AnsoftProject'","$begin 'HFSSModel'","$begin 'ModelSetup'",fixture['pp'],
        "$end 'ModelSetup'","$begin 'FieldsReporter'","$begin 'FieldsCalculator'",fixture['named'],
        "$end 'FieldsCalculator'","$end 'FieldsReporter'","$begin 'AnalysisSetup'","$begin 'SolveSetups'",
        fixture['setup'],"$end 'SolveSetups'","$end 'AnalysisSetup'","$end 'HFSSModel'","$end 'AnsoftProject'"])


class Data:
    def __init__(self,name,*,freq='100MHz',start=1,undefined=False):
        self.name=name;self.freq=freq;self.start=start
        self.axes=list(range(start,4));self.units_data={name:'mW'if name==lf.EXPRESSION or name.startswith('ExprCache(') else ''}
        self.intrinsics={'Pass':self.axes,'Freq':[freq],'Phase':['0deg']}
        self.active_variation=dict(lf.COMMON);self.units_sweeps={'Pass':''};self.primary_sweep='Pass'
        if name==lf.EXPRESSION or name.startswith('ExprCache('):self.real=[3e-7,3.01e-7,3.0101e-7]
        elif name.startswith(('ExprGoal','ExprPctGoal')):self.real=[1]*len(self.axes)
        elif name=='Max.DeltaS':self.real=[1e-3,9e-6,8e-6]
        else:self.real=[float('nan'),.5,.1]if undefined else [.5,.1]if start==2 else [0.2,.5,.1]
        self.bad_imag=False
    def get_expression_data(self,name,*,formula,convert_to_SI):
        assert name==self.name and convert_to_SI is False
        if formula=='real':return self.axes,self.real
        return False if self.bad_imag else (self.axes,[0]*len(self.axes))


class Reports:
    available_report_types=['Modal Solution Data','Convergence','Expression Cache','Expression Convergence']
    def __init__(self):self.requests=[];self.undefined=True;self.delta_start=1;self.mutate=None
    def available_quantities_categories(self,**kwargs):
        return ['unrelated','actual','Expression Cache','Expression Converge']if kwargs['report_category']=='Modal Solution Data'else['unrelated','actual']
    def available_report_quantities(self,*,report_category,quantities_category,**kwargs):
        if quantities_category=='unrelated':return ['Other']
        if report_category=='Modal Solution Data':
            return {'Expression Cache':['ExprCache('+lf.EXPRESSION+'1)'],
                'Expression Converge':['ExprPctDelta('+lf.EXPRESSION+'1)','ExprPctGoal('+lf.EXPRESSION+'1)']}.get(quantities_category,[])
        return {'Convergence':['Max.DeltaS'],'Expression Cache':[lf.EXPRESSION],
            'Expression Convergence':['ExprDelta('+lf.EXPRESSION+')','ExprGoal('+lf.EXPRESSION+')']}.get(report_category,[])
    def get_solution_data(self,*,expressions,variations,**kwargs):
        self.requests.append(dict(expressions=expressions,variations=variations,**kwargs))
        data=Data(expressions,freq=variations['Freq'][0],
            start=self.delta_start if expressions.startswith(('ExprDelta','ExprPctDelta'))else 1,
            undefined=self.undefined and expressions.startswith(('ExprDelta','ExprPctDelta')))
        if kwargs.get('report_category')=='Modal Solution Data':data.intrinsics.pop('Phase')
        if self.mutate:self.mutate(data)
        return data


def test_pinned_real_tuple_imag_false_preserves_real_raw_without_guessed_zeros(scratch):
    data=Data(lf.EXPRESSION);data.bad_imag=True;path=scratch/'raw.json'
    with pytest.raises(ValueError,match='no guessed zeros'):lf.expression_values(data,lf.EXPRESSION,path)
    value=json.loads(path.read_text())
    assert value['real_getter_observed']and value['imaginary_getter_repr']=='False'
    assert value['native_unit']=='mW'and len(value['real_representations'])==3
    data.bad_imag=False
    assert lf.expression_values(data,lf.EXPRESSION,scratch/'good.json')['real_values']==data.real


def test_report_context_uses_actual_units_equivalent_formats_and_refuses_one_hz_change(scratch):
    data=Data(lf.EXPRESSION);data.intrinsics['Freq']=[.1];data.units_sweeps['Freq']='GHz'
    data.active_variation['postCoaxP1']=500.;data.units_sweeps['postCoaxP1']='mW'
    expected={'Freq':('100MHz','frequency'),'postCoaxP1':('0.5W','power')}
    assert lf.observe_report_context(data,expected,scratch/'equal.json')['native_units']['Freq']=='GHz'
    for raw,unit in [(0.100000001,'GHz'),(float('nan'),'Hz'),('1e-999Hz','Hz'),(.1,'')]:
        data.intrinsics['Freq']=[raw];data.units_sweeps['Freq']=unit
        with pytest.raises(ValueError):lf.observe_report_context(data,expected,scratch/'changed.json')


@pytest.mark.parametrize('start,undefined',[(1,True),(2,False)])
def test_complete_loss_history_retains_undefined_or_missing_first_comparison_and_final_two_gates(scratch,start,undefined):
    reports=Reports();reports.delta_start=start;reports.undefined=undefined
    project=scratch/'CanonicalDesign.aedt';project.write_text(saved_text())
    app=SimpleNamespace(post=reports,project_file=project,osolution=SimpleNamespace(GetIncludePortPostProcessing=lambda:1))
    result=lf.observe_adaptive_cache(app,source(),scratch/'cache')
    assert result['native_loss_pass_ids']==[1,2,3]and result['native_relative_delta_percent'][-2:]==[.5,.1]
    assert result['first_comparison_explicitly_undefined']==undefined
    assert result['first_comparison_absent']==(start==2)
    assert not result['first_comparison_zero_fabricated']
    assert lf.observe_frequency_convergence(app,source(),scratch/'deltaS')['accepted']
    assert all(v['primary_sweep_variable']=='Pass'for v in reports.requests)


@pytest.mark.parametrize('mutation',[
    lambda d:d.intrinsics.update(Freq=['100000001Hz']),
    lambda d:d.intrinsics.update(Freq=['100MHz','14.01GHz']),
    lambda d:d.active_variation.update(postCoaxP1='0.500001W'),
    lambda d:d.active_variation.update(postCoaxP1='nanW'),
    lambda d:d.active_variation.update(postCoaxP1='1e-999W'),
    lambda d:d.units_data.update({d.name:'unknown'}),
    lambda d:setattr(d,'bad_imag',True),
    lambda d:setattr(d,'real',[3e-7,3.01e-7,float('nan')]),
])
def test_native_report_missing_changed_units_nonfinite_and_underflow_refuse_with_raw_retained(scratch,mutation):
    reports=Reports();reports.mutate=mutation
    project=scratch/'CanonicalDesign.aedt';project.write_text(saved_text())
    with pytest.raises((ValueError,TypeError)):
        lf.observe_adaptive_cache(SimpleNamespace(post=reports,project_file=project,osolution=SimpleNamespace(
            GetIncludePortPostProcessing=lambda:1)),source(),scratch/'cache')
    assert list((scratch/'cache').glob('*.json'))


def test_saved_actual_PP_cache_frequency_definition_and_pass_freq_readbacks_are_independent(scratch):
    app,values,_=native()
    app.odesign.GetModule=lambda name:SimpleNamespace(SaveNamedExpressions=lambda path,names,overwrite:
        Path(path).write_text(definition()),DoesNamedExpressionExists=lambda name:True)
    path=scratch/'CanonicalDesign.aedt';original=saved_text();path.write_text(original)
    ctor=source_constructor(path);identity=source_identity(path)
    assert lf.verify_saved(source(),path,app,phase='saved_before_reopen',evidence_dir=scratch,
        constructor=ctor,expected_identity=identity)['verified']
    equivalent=original.replace("Frequency='100MHz'","Frequency='0.1GHz'").replace('Delta=1e-05','Delta=0.00001')
    path.write_text(equivalent)
    assert lf.verify_saved(source(),path,app,phase='fresh_reopen_before_analyze',evidence_dir=scratch,
        constructor=ctor,expected_identity=identity)['verified']
    for index,(before,after)in enumerate([
        ("UseCacheFor('Pass', 'Freq')","UseCacheFor('Pass')"),
        ("Frequency='100MHz'","Frequency='100000001Hz'"),
        ('UseRelativeConvergence=1','UseRelativeConvergence=0'),
        ('MaxConvergenceDelta=1','MaxConvergenceDelta=2'),
        ('SaveAnyFields=true','SaveAnyFields=false'),
        ('SimValueContext(0, 0, 2','SimValueContext(1, 0, 2'),
        ('SurfaceLossDensity','OhmicLoss')]):
        if before=='SurfaceLossDensity':
            app.odesign.GetModule=lambda name:SimpleNamespace(SaveNamedExpressions=lambda p,n,o:
                Path(p).write_text(definition().replace(before,after)),DoesNamedExpressionExists=lambda name:True)
        path.write_text(original.replace(before,after));target=scratch/str(index);target.mkdir()
        with pytest.raises(ValueError):lf.verify_saved(source(),path,app,phase='saved_before_reopen',evidence_dir=target,
            constructor=ctor,expected_identity=identity)


def test_fresh_database_refuses_old_fields_before_analyze_and_requires_real_new_owner_and_full_roster(scratch):
    project=scratch/'CanonicalDesign.aedt';project.write_text('metadata-only fixture')
    proof=fields.before_analyze(source(),project,run_id='new-owner');native_database(project)
    app=SimpleNamespace(odesign=SimpleNamespace(GetNominalVariation=lambda:''),osolution=SimpleNamespace(
        GetValidISolutionList=lambda unused:['coax_full_network : ObservationFields'],HasFields=lambda s,v:True))
    with pytest.raises(ValueError):fields.observe(source(),project,app,proof,quantities=q)
    proof['original_native_analyze_returned_true']=True
    value=fields.observe(source(),project,app,proof,quantities=q)
    assert value['frequencies_hz']==FREQUENCIES and value['no_historical_C26_identity_substitution']
    with pytest.raises(ValueError):fields.before_analyze(source(),project,run_id='other')
    for key,changed in [('project_path','foreign'),('run_id',''),('old_C26_identity_admission_used',True),('setup','foreign')]:
        altered=deepcopy(proof);altered[key]=changed
        with pytest.raises(ValueError):fields.observe(source(),project,app,altered,quantities=q)
    header=Path(value['fields'][0]['header']);os.utime(header,ns=(proof['started_wall_ns']-1000,)*2)
    with pytest.raises(ValueError,match='Old/copied'):fields.observe(source(),project,app,proof,quantities=q)


def test_private_resource_reader_retains_unknown_schema_and_never_projects_a_single_frequency(scratch):
    contract=resources.from_study(source()['studies'][0],excitation_count=2)
    proof=dict(path=str(scratch/'raw.json'),run_id='new',project_path=str(scratch/'CanonicalDesign.aedt'),
        raw_profile_captured_before_save=True)
    contract['native_profile_observation']=proof
    tree=dict(schema='metaclaw.coax-lf-native-raw-profile/1',source_surface='results/profile',
        run_id='new',project_path=proof['project_path'],tree=dict(path=['results','profile'],properties={},children=[]))
    Path(proof['path']).write_text(json.dumps(tree))
    result=resources.assess(b'opaque pending native multi-frequency profile',expected_project='CanonicalDesign',
        expected_design='HFSSDesign1',expected_setup='coax_full_network',expected_frequency='14.01GHz',
        minimum_adaptive_passes=2,contract=contract)
    assert not result['accepted']and result['errors'] and json.loads(Path(proof['path']).read_text())==tree


def test_typed_synthetic_OO_contract_accounts_both_frequencies_every_pass_matrix_and_recovery():
    """A parser-unit contract only: this is not an observed vendor specimen."""
    def node(name,props=None,children=None,path=None):
        path=(path or [])+[name]
        value=dict(path=path,properties=props or {},children=children or [])
        def rebase(v,p):
            v['path']=p+[v['path'][-1]]
            for child in v['children']:rebase(child,v['path'])
        rebase(value,[])
        return value
    passes=[]
    for number in range(1,4):
        frequencies=[]
        for frequency in ['100MHz','14.01GHz']:
            frequencies.append(node('Frequency - '+frequency,children=[
                node('Matrix Solve',dict(Processor=4)),node('Field Recovery',dict(Excitations=2))]))
        passes.append(node('Adaptive Pass '+str(number),children=frequencies))
    tree=node('coax_full_network',children=passes)
    raw=dict(schema='metaclaw.coax-lf-native-raw-profile/1',source_surface='results/profile',run_id='synthetic',tree=tree)
    result=resources.observe_tree(raw,setup='coax_full_network')
    assert len(result['matrix_rows'])==len(result['recovery_rows'])==6
    lines=['process start']
    for number in range(1,4):
        for frequency in ['100MHz','14.01GHz']:
            lines.extend(['Adaptive Pass '+str(number)+'  Frequency: '+frequency,
                'Matrix Solve  Cores: 4,','Field Recovery  Excitations: 2'])
    lines.append('process end')
    bound=resources.bind_text_matrix_identities(lines,start=0,end=len(lines)-1,oo=result)
    assert len(bound['matrix_rows'])==6
    for before,after in [('Frequency: 100MHz','Frequency: 200MHz'),('Adaptive Pass 1','Adaptive Pass 2')]:
        changed=list(lines);changed[1]=changed[1].replace(before,after)
        with pytest.raises(ValueError):resources.bind_text_matrix_identities(changed,start=0,end=len(changed)-1,oo=result)
    for mutate in [
        lambda v:v['tree']['children'][0]['children'].pop(),
        lambda v:v['tree']['children'][0]['children'][0]['children'][0]['properties'].update(Processor=8),
        lambda v:v['tree']['children'][0]['children'][0]['children'].pop(),
        lambda v:v['tree']['children'].append(node('Unbound Solve',dict(Processor=4))),
        lambda v:v['tree']['children'][0]['children'][0]['properties'].update(Frequency='nanHz'),
        lambda v:v['tree']['children'][0]['children'][0]['properties'].update(Frequency='1e-999Hz'),
        lambda v:[r.update(path=['coax_full_network_suffix']+r['path'][1:])
            for p in v['tree']['children']for f in p['children']for r in f['children']],
        lambda v:[r.update(path=['WrongSetup']+r['path'][1:])
            for p in v['tree']['children']for f in p['children']for r in f['children']],
    ]:
        changed=deepcopy(raw);mutate(changed)
        with pytest.raises(ValueError):resources.observe_tree(changed,setup='coax_full_network')


def test_apply_uses_only_exact_design_PP_sources_and_original_surface_definition():
    app,values,magnitudes=native();values.clear();events=[]
    class Calc:
        def DoesNamedExpressionExists(self,name):return True
        def __getattr__(self,name):return lambda *args:events.append((name,args))
    app.odesign.GetModule=lambda module:Calc()if module=='FieldsReporter'else pytest.fail(module)
    props={};record=[]
    setup=SimpleNamespace(props=props,enable_adaptive_setup_multifrequency=lambda freqs,**options:
        record.append(('frequencies',freqs,options))or True,
        enable_expression_cache=lambda *args,**options:record.append(('cache',args,options))or True)
    app.get_setup=lambda name:setup
    built=dict(coax_material_geometry=dict(accepted=True,objects=[dict(node_id=n,object_name=n,raw_solve_inside='false')
        for n in ['inner_conductor','outer_conductor']]),coax_lf_fresh_blank=source_constructor('C:/synthetic/CanonicalDesign.aedt')['fresh_blank'])
    result=lf.apply(app,source(),built)
    assert values==lf.VARIABLES and magnitudes==list(lf.VARIABLES)
    assert props==dict(SaveAnyFields=True,SaveRadFieldsOnly=False)
    assert record[0]==('frequencies',['100MHz','14.01GHz'],dict(max_delta_s=1e-5))
    assert record[1][2]['intrinsics']==lf.INTRINSICS
    assert record[1][2]['use_cache_for_pass']and record[1][2]['use_cache_for_freq']
    assert [args[0]for name,args in events if name=='EnterQty']==['SurfaceLossDensity']*2
    assert [args[0]for name,args in events if name=='EnterSurf']==['inner_conductor','outer_conductor']
    assert not result['native_saved_properties_verified'] and not result['solver_execution_verified']
    with pytest.raises(ValueError,match='overwrite'):lf.apply(app,source(),built)
    values.clear();bad=deepcopy(built);bad['coax_material_geometry']['objects'][0]['raw_solve_inside']='true'
    with pytest.raises(ValueError,match='surface-loss treatment'):lf.apply(app,source(),bad)


def test_real_observer_sequence_analyze_raw_resident_cache_restore_then_backend_save_and_failure_preservation(scratch,monkeypatch):
    project=scratch/'CanonicalDesign.aedt';project.write_text('fresh metadata fixture');events=[]
    app=SimpleNamespace(analyze_setup=lambda:events.append('Analyze')or True,
        odesign=SimpleNamespace(GetNominalVariation=lambda:'',ExportConvergence=lambda s,v,p:Path(p).write_text('rawconv')),
        save_project=lambda:events.append('Save')or True)
    monkeypatch.setattr(resources,'capture_raw',lambda *a,**k:events.append('rawOO')or dict(verified=False))
    monkeypatch.setattr(lf,'observe_common_scalar',lambda *a,**k:events.append('resident')or dict(average_loss_w=1e-10))
    monkeypatch.setattr(lf,'observe_frequency_convergence',lambda *a,**k:events.append('allfreqS')or dict(accepted=True))
    monkeypatch.setattr(lf,'observe_adaptive_cache',lambda *a,**k:events.append('cache')or dict(final_cached_loss_w=1e-10))
    monkeypatch.setattr(lf,'restore_sources',lambda *a:events.append('restore')or dict(verified=True))
    def backend():
        assert app.analyze_setup()is True;events.append('backendSave');return dict(accepted=True)
    result,state=run.solve(app,SimpleNamespace(name='coax_full_network'),source(),project,scratch/'good',
        run_id='new',contract={},invoke=backend)
    assert result['accepted']and state['actual_analyze_call_receipt']['original_native_call_count']==1
    assert events==['Analyze','rawOO','resident','allfreqS','cache','restore','backendSave']
    events.clear()
    def refusal(*args,**kwargs):events.append('cache-refusal');raise RuntimeError('original cache refusal')
    monkeypatch.setattr(lf,'observe_adaptive_cache',refusal)
    with pytest.raises(RuntimeError,match='original cache refusal'):
        run.solve(app,SimpleNamespace(name='coax_full_network'),source(),project,scratch/'failed',
            run_id='new2',contract={},invoke=backend)
    assert events==['Analyze','rawOO','resident','allfreqS','cache-refusal','restore','Save']
    receipt=json.loads((scratch/'failed/terminal-solve-observations.json').read_text())
    assert receipt['actual_analyze_call_receipt']['original_native_call_count']==1
    assert not receipt['actual_analyze_call_receipt']['mandatory_observations_accepted']


def test_isolated_generated_LF_and_legacy_preflight_use_no_host_imports(scratch):
    from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script
    from simulation.test_hfss_coax_curvature import source as curved
    (scratch/'runner.py').write_text(render_hfss_pyaedt_script(),encoding='utf-8')
    for index,simir in enumerate([source(),curved()]):
        folder=scratch/str(index);folder.mkdir();(folder/'source.json').write_text(json.dumps(simir))
        code="""import importlib.util,sys
from pathlib import Path
p=Path.cwd();s=importlib.util.spec_from_file_location('isolated_lf',p.parent/'runner.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
e=p/'evidence';e.mkdir();r=m.main(['--input',str(p/'source.json'),'--project',str(p/'CanonicalDesign.aedt'),'--preflight','--version','2024.2','--evidence-dir',str(e)])
v=m.native_data.loads((e/'hfss-run-report.yaml').read_bytes());checks={c['name']:c for c in v['checks']}
for n in ['generic_native_solve_profile_admissible','setup_lowering_contracts_valid','outputs_lowering_valid','source_boundary_lowering_valid']:assert checks[n]['success'],(n,checks[n])
assert not any(n=='simulation' or n.startswith('simulation.') for n in sys.modules)
assert r in(0,2);print('LF/legacy isolated preflight PASS, native0')
"""
        child=subprocess.run([sys.executable,'-S','-c',code],cwd=folder,
            env=dict(os.environ,PYTHONPATH=''),capture_output=True,text=True,timeout=60)
        assert child.returncode==0,child.stdout+'\n'+child.stderr


def test_full_fresh_analyze_save_reopen_ASOL_all_sources_levels_restore_and_cleanup(scratch,monkeypatch):
    """Real orchestration + serialized metadata; Rust/native results are labeled boundary doubles."""
    from simulation.adapters.hfss_construction import coax_lf_exports as exports
    from metaclaw_solvers.hfss import transport
    project=scratch/'CanonicalDesign.aedt';events=[]
    app,values,magnitudes=native();phases=['0deg','0deg'];pp=app.variable_manager
    app.project_file=str(project)
    app.oproject.GetName=lambda:'CanonicalDesign';app.oproject.GetPath=lambda:str(scratch)
    app.odesign.GetNominalVariation=lambda:''
    app.odesign.ExportConvergence=lambda s,v,p:Path(p).write_text('synthetic opaque native convergence; not native evidence')
    app.osolution.GetAllSourcePhases=lambda:list(phases)
    app.osolution.GetExcitationScaling=lambda p,m:['actual boundary fixture',p,str(m)]
    app.osolution.GetValidISolutionList=lambda unused:['coax_full_network : ObservationFields']
    app.osolution.HasFields=lambda s,v:True
    def edit(assigned,**options):
        assert options==dict(include_port_post_processing=True,max_available_power=None,use_incident_voltage=False)
        magnitudes[:]=[assigned[p+':1'][0]for p in ['P1','P2']]
        phases[:]=[assigned[p+':1'][1]for p in ['P1','P2']];events.append('source');return True
    app.edit_sources=edit
    present=[False]
    class Calculator:
        def DoesNamedExpressionExists(self,name):return present[0]
        def AddNamedExpression(self,name,category):
            assert name==lf.EXPRESSION and category=='Fields';present[0]=True
        def CalcStack(self,*a):pass
        def CopyNamedExprToStack(self,name):assert name==lf.EXPRESSION
        def EnterQty(self,value):assert value in ['E','H','SurfaceLossDensity']
        def CalcOp(self,value):assert value in ['Integrate','ScalarX','ScalarY','ScalarZ','Real','Imag','+']
        def EnterSurf(self,value):assert value in ['inner_conductor','outer_conductor']
        def CalculatorWrite(self,path,solution,intrinsics):Path(path).write_text('synthetic average W\n0.001W\n')
        def SaveNamedExpressions(self,path,names,overwrite):
            assert names==[lf.EXPRESSION]and overwrite is False;Path(path).write_text(definition())
        def ExportToFile(self,path,points,solution,intrinsics,options):
            assert len(Path(points).read_text().splitlines())==3841
            assert solution=='coax_full_network : ObservationFields'
            Path(path).write_text('BOUNDARY DOUBLE ONLY; no native vector/physics evidence\n');events.append('field')
    analysis=SimpleNamespace(GetSetups=lambda:[])
    app.odesign.GetModule=lambda module:({'FieldsReporter':Calculator(),
        'AnalysisSetup':analysis,
        'BoundarySetup':SimpleNamespace(GetExcitations=lambda:[])}[module])
    app.post=Reports();app.save_project=lambda:events.append('Save')or True
    app.desktop_class=SimpleNamespace(aedt_process_id=99,port=12345)
    app.results_directory=str(scratch/'CanonicalDesign.aedtresults')
    app.modeler.object_names=[];values.clear()
    identity=source_identity(project,'synthetic-owner')
    blank=lf.observe_blank(app,source(),project,identity)
    app.modeler.object_names=['inner_conductor','outer_conductor','dielectric','port_in','port_out']
    app.get_setup=lambda name:SimpleNamespace(props={},
        enable_adaptive_setup_multifrequency=lambda *args,**kwargs:True,
        enable_expression_cache=lambda *args,**kwargs:True)
    construction=dict(coax_lf_fresh_blank=blank,coax_material_geometry=dict(accepted=True,objects=[
        dict(node_id=n,object_name=n,raw_solve_inside='false')for n in ['inner_conductor','outer_conductor']]))
    construction['coax_lf_expression']=lf.apply(app,source(),construction)
    assert len(construction['coax_lf_expression']['constructor']['calculator_calls'])==10
    project.write_text(saved_text())
    fixture=json.loads((Path(__file__).parent/'tests/fixtures/coax-lf-v242-native-export-and-setup.json').read_text())
    construction['setups']=deepcopy(fixture['setup_records'])
    assert lf.verify_saved_setup_records(source(),project,construction['setups'])['verified']
    analysis.GetSetups=lambda:['coax_full_network']
    analysis.GetSweeps=lambda name:['ObservationFields','AllHarmonics']
    from simulation.adapters.hfss_construction import coax_coupling
    assert coax_coupling.verify_reopened_sweeps(app,source(),project,construction['setups'])['native_reopen_verified']
    class OO:
        def GetPropNames(self):return ['NativeFormatPending']
        def GetPropValue(self,key):return 'raw complete retained, not a native positive specimen'
        def GetChildNames(self):return []
    app.get_oo_object=lambda *args:OO()
    def analyze():events.append('Analyze');native_database(project);return True
    app.analyze_setup=analyze
    contract=resources.from_study(source()['studies'][0],excitation_count=2)
    def backend():
        assert app.analyze_setup()is True
        events.append('backendSave');assert app.save_project()
        return dict(accepted=True,scope='Synthetic resource boundary; not resource/native evidence')
    result,state=run.solve(app,SimpleNamespace(name='coax_full_network'),source(),project,scratch/'solve',
        run_id='synthetic-owner',contract=contract,invoke=backend)
    assert result['accepted']and events.count('Analyze')==1
    assert contract['native_profile_observation']['raw_profile_captured_before_save']
    opened=['CanonicalDesign']
    def close(name):assert name=='CanonicalDesign';opened.clear();events.append('Close')
    def open_project(path):assert Path(path)==project;opened.append('CanonicalDesign');events.append('Open');return app.oproject
    desktop=SimpleNamespace(aedt_process_id=99,odesktop=SimpleNamespace(CloseProject=close,
        OpenProject=open_project,GetProjectList=lambda:list(opened)))
    def factory(**options):
        assert options['aedt_process_id']==99 and options['port']==12345
        events.append('FreshWrapper');return SimpleNamespace(**app.__dict__)
    monkeypatch.setattr(transport,'bind_project_lock',lambda owner,path:events.append('Lock'))
    monkeypatch.setattr(run,'observe_reopened_physics',lambda *args:events.append('uncached-physical-readback')or
        dict(boundary_double_only=True,legacy_gate_arithmetic_unchanged=True))
    fresh,reopened=run.reopen_observe(app,source(),project,scratch/'reopen',state=state,
        desktop=desktop,factory=factory,port=12345,ownership=dict(process=dict(process_id=99)),quantities=q,
        built=construction,backend=SimpleNamespace(native_quantities=q),expected_identity=identity)
    assert fresh is not app and reopened['fresh_database']['frequencies_hz']==FREQUENCIES
    assert coax_coupling.verify_reopened_sweeps(fresh,source(),project,construction['setups'])['native_reopen_verified']
    assert reopened['cached_loss_w']!=reopened['resident_loss_w'] # all three are retained, never corrected.
    assert reopened['resident_loss_w']==reopened['fresh_reopen_loss_w']==.001
    def drive(role):
        powers=([1.,0.]if role=='P1_only'else[0.,1.]if role=='P2_only'else[.5,.5])
        return dict(role=role,incident_wave_sqrt_w=[dict(re=1.,im=0.),dict(re=0.,im=0.)],
            port_powers_w=powers,port_phases_deg=[0.,180.]if role=='differential'else[0.,0.])
    initial=[drive(v)for v in ['P1_only','P2_only','common','differential']]
    balanced=[initial[2],initial[3]]+[drive(v)for v in ['real_plus','real_minus','imaginary_plus','imaginary_minus']]
    def boundary(argv,**options):
        operation=json.loads(Path(argv[1]).read_text())['operation'];action=operation['action']
        if action=='roster_counts':value=dict(points_m=[[0.,0.,0.]]*3840,groups=[{}]*16)
        elif action=='initial_sources':value=dict(drives=initial)
        elif action=='raw_network':value=dict(samples=[dict(frequency_hz=f,scattering=[])for f in FREQUENCIES])
        elif action=='loss_total':value=dict(total_loss_w=.002)
        elif action=='integrate_native_counts':
            assert operation['counts']==[64,128,256,512] and len(operation['channels'])==12
            assert all(Path(v['path']).is_file()for v in operation['channels'])
            value=dict(levels=[dict(count=n,voltage_rms_v=[dict(re=1.,im=0.),dict(re=0.,im=0.)])for n in exports.COUNTS])
        elif action=='resolution_floor':value=dict(minimum_resolved_direct_loss_w=1e-20)
        elif action=='plan':value=dict(drives=balanced)
        elif action=='reduce':value=dict(numerical_checks_accepted=True,boundary_double_only=True)
        else:raise AssertionError(action)
        Path(argv[2]).write_text(json.dumps(dict(schema='metaclaw.coax-field-loss-reference-operation/1',
            physical_qualified=False,native_authority_verified=False,result=value)))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(exports.subprocess,'run',boundary)
    wrapper=SimpleNamespace(native_quantities=q,retained_bound_member=lambda bound,name:(Path('synthetic-helper.exe'),b''))
    built=dict(port_excitations=[dict(excitation_id=p,boundary_name=p,readback_verified=True)for p in ['P1','P2']],
        node_object_map={p:p for p in ['inner_conductor','outer_conductor']})
    reference=exports.export_reference(fresh,source(),built,project,scratch/'export',bound_runtime={},
        backend=wrapper,run_id='synthetic-owner',database=reopened['fresh_database'],native_network_path='synthetic.s2p')
    assert len(reference['rows'])==8 and all(len(v['measurements'])==8 for v in reference['rows'])
    assert all([r['count']for r in v['reduced_by_count']]==[64,128,256,512]for v in reference['rows'])
    assert events.count('field')==768 and events.count('Analyze')==1
    functional=lf.common_scalar_consistency(state,reopened,reference)
    assert not functional['accepted']and len(functional['pairs'])==6 and not functional['errors']
    assert len(reference['rows'])==8 and len(reference['native_files'])>768 # failed gate preserves complete acquisition.
    consistent_state=deepcopy(state);consistent_reopen=deepcopy(reopened)
    consistent_state['native_expression_cache']['final_cached_loss_w']=.002
    consistent_state['resident_loss_before_backend_save']['average_loss_w']=.002
    consistent_reopen['fresh_reopen_loss']['average_loss_w']=.002
    assert lf.common_scalar_consistency(consistent_state,consistent_reopen,reference)['accepted']
    assert reference['source_restored_before_save']['verified'] and magnitudes==list(lf.VARIABLES)
    assert values==lf.VARIABLES and phases==['0deg','0deg']
    fresh.save_project();events.append('Release')
    assert events[-2:]==['Save','Release'] and not reference['physical_qualified']
