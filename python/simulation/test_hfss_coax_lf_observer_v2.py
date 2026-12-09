"""Source-only /2 checks. External raw replays do not run a solver or prove restart."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import os
import shutil
import subprocess
import sys
import tempfile
import pytest
from simulation.adapters.hfss_construction import coax_lf_checkpoint as c
from simulation.adapters.hfss_construction import coax_lf_checkpoint_run as run
from simulation.adapters.hfss_construction import coax_lf_expression as lf
from simulation.adapters.hfss_construction import coax_lf_reindex as reindex
from simulation.adapters.hfss_construction import coax_lf_resources as resources
from simulation.test_hfss_coax_lf_checkpoint import source
from simulation.test_hfss_coax_lf_pipeline import saved_text


@pytest.fixture
def scratch():
    root=Path(__file__).parents[2]/'tmp';root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='lf3-v2-',dir=root)as value:yield Path(value)


def test_opt_in_version_preserves_old_action_and_all_no_solver_authorities():
    value=source();assert c.observation_version(value)==1
    value['metadata']['coax_coupling'][c.KEY]['action']=c.ACTION_V2
    plan=c.plan(value,base_plan=lambda _:dict(accepted=True,profile=c.LF_PROFILE))
    assert plan['profile']==c.PROFILE_V2 and plan['observation_version']==2
    assert plan['fresh_analysis_required']is plan['native_Analyze_allowed']is plan['continuation_authorized']is False
    assert c.observation_version(source())==1
    scope={'__name__':'isolated_lf3_v2_source'}
    exec(compile(Path(c.__file__).read_text(),c.__file__,'exec'),scope)
    assert scope['plan'](value,base_plan=lambda _:dict(accepted=True,profile=c.LF_PROFILE))['profile']==c.PROFILE_V2


def test_pinned_block_list_detaches_without_subclass_native_methods():
    from ansys.aedt.core.internal.grpc_plugin_dll_class import AedtBlockObj
    original=AedtBlockObj(['NAME:mat',AedtBlockObj(['NAME:PhysicsTypes','set:=',['Electromagnetic']]),'conductivity:=','58000000'])
    result=run.detached(original,[])
    assert type(result)is list and type(result[1])is list and result[1][2]==['Electromagnetic']
    result[1][2].append('changed');assert original[1][2]==['Electromagnetic']
    class Hostile(list):
        def __iter__(self):raise AssertionError('subclass iterator executed')
        def __len__(self):raise AssertionError('subclass len executed')
        def __getitem__(self,key):raise AssertionError('subclass accessor executed')
    assert run.detached(Hostile(['NAME:mat',Hostile([1])]),[])==['NAME:mat',[1]]


@pytest.mark.parametrize('name',['Save','SaveAs','Analyze','EditSources','EditSetup','ImportMesh','ChangeProperty'])
def test_detached_block_cannot_escape_readonly_facade(name):
    native=SimpleNamespace(**{name:lambda:pytest.fail('native mutator reached')})
    proxy=run.detached([{'nested':[native]}],[])[0]['nested'][0]
    with pytest.raises(ValueError):getattr(proxy,name)()


def native_nominal(**changes):
    state=dict(physical=[],pp=list(lf.VARIABLES),defaults=dict(lf.VARIABLES));state.update(changes)
    app=SimpleNamespace(odesign=SimpleNamespace(GetVariables=lambda:state['physical'],
        GetPostProcessingVariables=lambda:state['pp'],GetVariableValue=lambda key:state['defaults'][key]))
    return app


def test_nominal_variation_consumes_actual_pp_inventory_and_equivalent_power():
    observed=run.validate_physical_nominal(native_nominal(),"postCoaxP1='1000mW' postCoaxP2='0W'")
    assert observed['physical_variation']=='' and observed['postprocessing_only_verified']


@pytest.mark.parametrize('literal',["postCoaxP1='1W' postCoaxP2='0W' physical='1'",
    "postCoaxP1='1W' postCoaxP1='0W'","postCoaxP1='1.000001W' postCoaxP2='0W'",
    "postCoaxP1='nanW' postCoaxP2='0W'","postCoaxP1='1e-999W' postCoaxP2='0W'","postCoaxP1='1W'"])
def test_nominal_changed_missing_extra_nonfinite_and_underflow_refuse(literal):
    with pytest.raises(ValueError):run.validate_physical_nominal(native_nominal(),literal)


def test_physical_variable_or_foreign_pp_inventory_refuses():
    for app in [native_nominal(physical=['gap']),native_nominal(pp=['postCoaxP1','foreign']),
        native_nominal(defaults={'postCoaxP1':'2W','postCoaxP2':'0W'})]:
        with pytest.raises(ValueError):run.validate_physical_nominal(app,"postCoaxP1='1W' postCoaxP2='0W'")


class Data:
    def __init__(self,name,*,modal=True,passes=False,unit=''):
        self.name=name;self.units_data={name:unit};self.primary_sweep='Pass'if passes else'Freq'
        self.axis=list(range(1,9))if passes else[.1]
        self.intrinsics={'Freq':[.1]};self.units_sweeps={'Freq':'GHz','Pass':''}
        if passes:self.intrinsics['Pass']=self.axis
        if not modal:self.intrinsics['Phase']=[0.];self.units_sweeps['Phase']='deg'
        self.active_variation={'postCoaxP1':500.,'postCoaxP2':.5}
        self.units_sweeps.update(postCoaxP1='mW',postCoaxP2='W')
    def get_expression_data(self,name,*,formula,convert_to_SI):
        assert name==self.name and not convert_to_SI
        return self.axis,[2.2719421647885597e-10 if formula=='real'else 0]*len(self.axis)


def test_modal_phase_na_is_category_specific_and_fields_still_require_actual_phase(scratch):
    modal=Data('S(1,1)');calls=[]
    app=SimpleNamespace(post=SimpleNamespace(get_solution_data=lambda **kw:calls.append(kw)or modal))
    raw,context=run.report(app,'S(1,1)','Modal Solution Data','coax_full_network:LastAdaptive',scratch,
        frequency='100MHz',observation_version=2)
    assert 'Phase'not in calls[0]['variations'] and context['phase_intrinsic']['status']=='not_applicable'
    run.semantic_context(context,context)
    folder=scratch/'fields';folder.mkdir()
    with pytest.raises(ValueError,match='context|Phase'):
        run.report(app,'S(1,1)','Fields','x',folder,frequency='100MHz',observation_version=2)


@pytest.mark.parametrize('unit',['V','nanW','1e-999W',None])
def test_unknown_loss_unit_never_becomes_watts(unit):
    with pytest.raises(ValueError):lf.explicit_loss(dict(native_unit=unit,real_values=[1.]),{})


def test_blank_native_loss_unit_is_retained_but_unqualified_no_watt_fallback():
    raw=dict(native_unit='',real_values=[2.2719421647885597e-10])
    result=lf.explicit_loss(raw,{'actual':'context'})
    assert result['observation_status']=='unqualified_missing_native_unit'
    assert result['physical_unit_qualified']is False and result['unit_fallback_used']is False
    assert 'loss_w'not in result
    assert lf.explicit_loss(dict(native_unit='mW',real_values=[2.]),{})['loss_w']==[.002]


@pytest.mark.parametrize('literal',['nan','inf','1e-999','0','-1'])
def test_loss_nonfinite_underflow_nonpositive_native_value_refuses(literal):
    value=float(literal)
    with pytest.raises(ValueError):lf.explicit_loss(dict(native_unit='',real_values=[value]),{})


def test_mesh_unit_format_uses_shared_physical_parser_not_expected_unit_fallback(scratch):
    expected=dict(total_tets=7,body_tets={0:2,6:5})
    path=scratch/'stats'
    for unit in ['mm','m','um']:
        path.write_text('0 | 2 |\n6 | 5 |\nNumTotalTets 0007\nUser_Units '+unit+'\n')
        assert run.observe_mesh(path,expected,physical_unit_formats=True)['unit']==unit
    for unit in ['','nan','1e-999m','W']:
        path.write_text('0 | 2 |\n6 | 5 |\nNumTotalTets 7\nUser_Units '+unit+'\n')
        with pytest.raises(ValueError):run.observe_mesh(path,expected,physical_unit_formats=True)


def test_modal_unknown_extra_context_and_phase_cannot_hide_in_variation(scratch):
    data=Data('S(1,1)');data.active_variation['Phase']='0deg'
    app=SimpleNamespace(post=SimpleNamespace(get_solution_data=lambda **kw:data))
    with pytest.raises(ValueError):run.report(app,data.name,'Modal Solution Data','x',scratch,
        frequency='100MHz',observation_version=2)


def cache_binding(scratch):
    path=scratch/'CanonicalDesign.aedt';path.write_text(saved_text())
    return lf.saved_cache_binding(path,c.SETUP)


def test_exact_native_cache_categories_and_advertised_title_wrappers(scratch):
    cache=cache_binding(scratch);calls=[]
    def quantities(**kw):
        calls.append(kw);assert kw['report_category']=='Modal Solution Data'
        return ['ExprCache('+cache['Title']+')']if kw['quantities_category']=='Expression Cache'else[
            'ExprPctDelta('+cache['Title']+')','ExprPctGoal('+cache['Title']+')']
    app=SimpleNamespace(post=SimpleNamespace(available_quantities_categories=lambda **kw:
        ['Expression Cache','Expression Converge'],available_report_quantities=quantities))
    assert lf.cache_quantities(app,'x','Expression Cache',cache,scratch/'cache.json')==['ExprCache(CoaxCommonCopperLoss1)']
    assert len(lf.cache_quantities(app,'x','Expression Converge',cache,scratch/'conv.json'))==2
    assert len(calls)==2
    changed=dict(cache,Expression='Other')
    with pytest.raises(ValueError):lf.cache_quantities(app,'x','Expression Cache',changed,scratch/'bad.json')


def profile():
    def node(path,props=None,children=None):return dict(path=path,properties=props or {},children=children or [])
    base=['results','profile',c.SETUP];passes=[]
    for index in range(1,10):
        path=base+['Adaptive Pass '+str(index)+' Group'];groups=[]
        for frequency in (['100MHz','14.01GHz']if index<9 else['14.01GHz']):
            fp=path+['Frequency - '+frequency+' Group']
            groups.append(node(fp,children=[node(fp+['Matrix Solve Group'],{'Processor':'4'}),
                node(fp+['Field Recovery Group'],{'Excitations':'2'})]))
        passes.append(node(path,children=groups))
    return dict(schema='metaclaw.coax-lf-native-raw-profile/1',source_surface='results/profile',run_id='source-unit',
        tree=node(['results','profile'],children=[node(base,children=passes)]))


def test_partial_native_profile_retains_all17_and_cannot_admit_completed_solve():
    raw=profile();value=resources.observe_partial_checkpoint(raw,setup=c.SETUP)
    assert len(value['matrix_rows'])==len(value['recovery_rows'])==17
    assert value['completed_passes']==list(range(1,9)) and value['incomplete_passes'][0]['adaptive_pass']==9
    assert value['ordinary_completed_solve_accepted']is value['checkpoint_usable']is value['continuation_authorized']is False
    with pytest.raises(ValueError):resources.observe_tree(raw,setup=c.SETUP)


@pytest.mark.parametrize('change',['nan','underflow','frequency','core','recovery','unknownrole'])
def test_partial_profile_does_not_relax_frequency_source_or_resource_gates(change):
    raw=profile();group=raw['tree']['children'][0]['children'][0]['children'][0]
    if change in ('nan','underflow','frequency','unknownrole'):
        group['path'][-1]={'nan':'Frequency - nanHz Group','underflow':'Frequency - 1e-999Hz Group',
            'frequency':'Frequency - 100000001Hz Group','unknownrole':'Frequency - 100MHz Strange'}[change]
    if change=='core':group['children'][0]['properties']['Processor']='5'
    if change=='recovery':group['children'][1]['properties']['Excitations']='1'
    with pytest.raises(ValueError):resources.observe_partial_checkpoint(raw,setup=c.SETUP)


@pytest.mark.parametrize('literal',["'postCoaxP1=\\'500mW\\' postCoaxP2=\\'0.5W\\''",
    "'postCoaxP1=\\'0.5W\\' postCoaxP2=\\'500mW\\''"])
def test_reindex_metadata_parses_physical_pp_formats(literal):
    assert reindex._value(literal)==('postprocessing-power-variation',(('postCoaxP1',.5),('postCoaxP2',.5)))


@pytest.mark.parametrize('value',['nan','inf','1e-999','-1e999'])
def test_reindex_nonfinite_or_underflow_native_identity_refuses(value):
    with pytest.raises(ValueError):reindex._value(value)


@pytest.fixture
def raw_roots():
    value=os.environ.get('METACLAW_LF3_RAW_REPLAY_ROOT')
    if not value:pytest.skip('Private retained raw replay requires explicit external root')
    root=Path(value);assert root.is_dir()
    return root/'nrflf03/m0/native/project',root/'nrflo1/m0/native/project',root/'nrflo1/m0/native/exports/lf3-checkpoint-observation/open0'


def test_actual_retained_native_complete_metadata_payload_mesh_fields_and_partial_profile(raw_roots):
    original,copied,raw=raw_roots
    value=reindex.compare_copy_transition(original,copied)
    assert len(value['moved_payloads'])==148 and len(value['removed_metadata'])==3
    assert value['original_live_protection_verified']is False
    assert value['checkpoint_usable']is value['physical_qualified']is value['continuation_authorized']is False
    mesh=run.observe_mesh_v2(raw/'native-mesh.ms',copied/'CanonicalDesign.aedt')
    assert mesh['named_total_tets']==33220 and mesh['background_tets']==8601 and mesh['total_tets']==41821
    assert c.field_database(copied/'CanonicalDesign.aedt',observation_version=2)['verified']
    parsed=resources.observe_partial_checkpoint(json.loads((raw/'profile-raw.json').read_text()),setup=c.SETUP)
    assert len(parsed['matrix_rows'])==17
    with pytest.raises(ValueError):resources.observe_tree(json.loads((raw/'profile-raw.json').read_text()),setup=c.SETUP)


@pytest.mark.parametrize('change',['source','frequency','variation','missingmap','extra','nonfinite','underflow'])
def test_actual_metadata_golden_tamper_refuses(raw_roots,scratch,change):
    original,copied,_=raw_roots
    new=scratch/'copy';target=new/reindex.PUBLIC;target.parent.mkdir(parents=True)
    text=(copied/reindex.PUBLIC).read_text()
    mutations={'source':('coax_full_network','foreign'),'frequency':('Frequencies(100000000, 14010000000)',
        'Frequencies(100000001, 14010000000)'), 'variation':('ID=202','ID=203'),
        'missingmap':('Vmap(66, 180)','Vmap(66, 181)'),
        'extra':("$end 'SolutionBlock1'","Extra=1\n$end 'SolutionBlock1'"),
        'nonfinite':('VersionID=66','VersionID=nan'),'underflow':('VersionID=66','VersionID=1e-999')}
    before,after=mutations[change];assert before in text
    target.write_text(text.replace(before,after,1))
    with pytest.raises(ValueError):reindex.metadata_transition(original,new)


def test_actual_copper_GetData_nested_vendor_blocks_reach_existing_scalar_gate(raw_roots):
    import ast
    from ansys.aedt.core.internal.grpc_plugin_dll_class import AedtBlockObj
    from simulation.adapters.hfss_construction import material_constitutive,quantities
    _,_,raw=raw_roots
    ledger=json.loads((raw/'native-calls.json').read_text())
    rows=[v for v in ledger if v.get('method')=='GetData' and v.get('raw_return','').startswith('[')]
    assert rows
    values=ast.literal_eval(rows[0]['raw_return'])
    def blocks(v):return AedtBlockObj([blocks(x)for x in v])if type(v)is list else v
    detached=run.detached(blocks(values),[])
    spec=dict(native_name='mat_coupon_copper_58msm',properties=dict(permittivity=1.,permeability=1.,conductivity=58000000.),
        setters=[dict(hfss_property=k,parameterized=False,nominal=v)for k,v in
            dict(permittivity=1.,permeability=1.,conductivity=58000000.).items()])
    assert material_constitutive.verify_scalar_definition(detached,spec,None,{},quantities,{})['verified']


def test_v2_fresh_repeat_keeps_unknown_unit_and_partial_profile_unqualified():
    from simulation.test_hfss_coax_lf_checkpoint_guards import observations
    left=observations()
    for name in ['cache-history','resident-common']:
        value=left['blocks'][name]['value'];value.pop('loss_w')
        value.update(lf.explicit_loss(dict(native_unit='',real_values=[2.2719421647885597e-10]),value['context']))
    for name in ['matrix-0','matrix-1']:
        for item in left['blocks'][name]['value'].values():
            item['context']['verified_native_physical_literals'].pop('Phase')
            item['context']['phase_intrinsic']=dict(status='not_applicable',report_category='Modal Solution Data',native_returned=False)
    right=deepcopy(left)
    assert run.semantic_repeat(left,right)['verified']
    assert 'loss_w'not in right['blocks']['resident-common']['value']
    right['blocks']['resident-common']['value']['native_values'][0]*=1.001
    with pytest.raises(ValueError):run.semantic_repeat(left,right)


def test_v2_actual_transition_is_required_between_two_closes_no_save_or_solver(scratch,monkeypatch):
    events=[];opened=[];project=scratch/'CanonicalDesign.aedt';project.write_text('lifecycle boundary double')
    value=source();value['metadata']['coax_coupling'][c.KEY]['action']=c.ACTION_V2
    proof=dict(schema='metaclaw.coax-lf3-observed-existing-lineage/1',verified=True,observation_version=2,
        copied_without_ASOL_substitution=True,project_path=str(project.resolve()))
    def validate(proof):
        assert ('native_transition'in proof)==bool(events)
        return dict(source_unit_only=True)
    monkeypatch.setattr(c,'validate_before_open',validate)
    def observe(*args,**kwargs):
        assert kwargs['owner_run_id']=='new-owner'
        return dict(accepted=True,blocks={})
    monkeypatch.setattr(run,'observe',observe)
    monkeypatch.setattr(run,'semantic_repeat',lambda *a:dict(verified=True,source_unit_only=True))
    def capture(proof,*,run_id,native_close_receipt):
        assert native_close_receipt==dict(open_index=0,project_closed=True,save_requested=False)
        assert opened==[];events.append('transition')
        return dict(verified=True,source_unit_only=True)
    monkeypatch.setattr(reindex,'capture',capture)
    monkeypatch.setattr(reindex,'analyze',lambda proof:dict(verified=True,source_unit_only=True))
    desktop=SimpleNamespace(aedt_process_id=99,port=9000,odesktop=SimpleNamespace(
        OpenProject=lambda p:opened.append('CanonicalDesign')or SimpleNamespace(GetName=lambda:'CanonicalDesign'),
        GetProjectList=lambda:list(opened)))
    def close(name,*,save):assert save is False;opened.clear()
    result=run.run(desktop,lambda **kw:SimpleNamespace(desktop_class=desktop,close_project=close),
        value,project,scratch/'out',proof=proof,backend=None,run_id='new-owner')
    assert events==['transition'] and len(result['close_events'])==2
    assert result['query_contract_complete']is True
    assert result['ordinary_solve_success']is result['checkpoint_usable']is result['continuation_authorized']is False


@pytest.mark.parametrize('change',['payload','extra','missing','project','reparse','collision'])
def test_full_member_byte_and_containment_refusals_from_actual_metadata(raw_roots,scratch,change):
    original,copied,_=raw_roots
    old=scratch/'old';new=scratch/'new';old.mkdir();new.mkdir()
    for root,reference,names in [(old,original,[reindex.PUBLIC,reindex.PRIVATE]),(new,copied,[reindex.PUBLIC])]:
        for name in names:
            target=root/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((reference/name).read_bytes())
        (root/'CanonicalDesign.aedt').write_text('explicit synthetic source placeholder')
    for name in reindex.REMOVED-{reindex.PRIVATE}:
        target=old/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(b'')
    old_file=old/'CanonicalDesign.aedtresults/HFSSDesign1.results/DV51_S50_V180_F195/fields.evtrs_0'
    new_file=new/reindex.mapped_path(old_file.relative_to(old).as_posix(),{180:66})
    old_file.parent.mkdir(parents=True);new_file.parent.mkdir(parents=True)
    old_file.write_bytes(b'untouched opaque physical payload');new_file.write_bytes(old_file.read_bytes())
    assert len(reindex.compare_copy_transition(old,new)['moved_payloads'])==1
    if change=='payload':new_file.write_bytes(b'changed opaque physical payload')
    if change=='missing':new_file.unlink()
    if change=='extra':(new/'unknown').write_text('extra')
    if change=='project':(new/'CanonicalDesign.aedt').write_text('changed source')
    if change=='collision':
        target=old/new_file.relative_to(new);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(new_file.read_bytes())
    if change=='reparse':
        target=new/'alias'
        try:target.symlink_to(old,target_is_directory=True)
        except OSError:pytest.skip('Symlink privilege unavailable; existing Windows junction suite covers reparse')
    with pytest.raises(ValueError):reindex.compare_copy_transition(old,new)


def test_bound_private_v2_imports_and_pure_plan_have_no_host_simulation_fallback(scratch):
    package=scratch/'bound_construction';package.mkdir();(package/'__init__.py').write_text('')
    # Private helper dependency check only. The real canonical loader/complete
    # package entrypoint is checked separately by the bound-runtime caller suite.
    for path in Path(c.__file__).parent.glob('*.py'):
        if path.name!='__init__.py':shutil.copyfile(path,package/path.name)
    value=source();value['metadata']['coax_coupling'][c.KEY]['action']=c.ACTION_V2
    (scratch/'input.json').write_text(json.dumps(value))
    code="""import json,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from bound_construction import coax_lf_checkpoint as c,coax_lf_checkpoint_run as run,coax_lf_reindex as reindex,coax_lf_resources as resources
v=json.loads(Path('input.json').read_text());p=c.plan(v,base_plan=lambda _:dict(accepted=True,profile=c.LF_PROFILE))
assert p['accepted'] and p['profile']==c.PROFILE_V2 and p['native_Analyze_allowed']is False
assert reindex.SCHEMA=='metaclaw.coax-lf-native-copy-transition/1'
assert not any(n=='simulation' or n.startswith('simulation.') for n in sys.modules)
assert all(Path(m.__file__).is_relative_to(Path.cwd()) for n,m in sys.modules.items() if n.startswith('bound_construction'))
print('isolated private v2 import/pure plan PASS; canonical shared admission remains separate')
"""
    result=subprocess.run([sys.executable,'-S','-c',code],cwd=scratch,env=dict(os.environ,PYTHONPATH=''),
        capture_output=True,text=True,timeout=20)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
