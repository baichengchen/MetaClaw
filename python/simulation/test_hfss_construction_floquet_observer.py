from types import SimpleNamespace
import copy
import hashlib
import pytest
from simulation.adapters.hfss_construction import floquet_observer as f


def native_fixture(value, *, invalid=None, candidate_listed=False, oo_override=None, port_name='Floquet1'):
    calls=[]
    def prop(label, interface):
        calls.append((interface,label))
        if label==f.INVALID:return invalid
        if label in f.CANDIDATES:return oo_override if interface=='OO' and oo_override is not None else value
        return {'Name':port_name,'Type':'Floquet Port','Num Modes':'2','Deembed':False}[label]
    names=['Name','Type','Num Modes','Deembed']+(list(f.CANDIDATES) if candidate_listed else [])
    port=SimpleNamespace(GetPropNames=lambda flag:names,GetChildNames=lambda:[],GetPropValue=lambda label:prop(label,'OO'))
    group=SimpleNamespace(GetChildObject=lambda name:port)
    design=SimpleNamespace(GetName=lambda:'Model',GetDesignType=lambda:'HFSS',GetSolutionType=lambda:'Modal',
        GetChildObject=lambda name:group,GetModule=lambda name:SimpleNamespace(GetBoundaryAssignment=lambda name:[7]),
        GetProperties=lambda *args:names,GetPropertyValue=lambda tab,server,label:prop(label,'Tab'))
    return design,calls


def observe(value, **kwargs):
    design,calls=native_fixture(value,**kwargs)
    result=f.observe_port(design,design_name='Model',port_name='Floquet1',source_identity=('a' if value is True else 'b')*64,
                          expected_modes=2,source_requested_renormalize=value if type(value) is bool else False,assert_ownership=lambda:None)
    return result,calls


def test_direct_queries_include_candidates_omitted_from_enumeration_and_compare_controls():
    yes,calls=observe(True)
    no,_=observe(False)
    assert yes['port_getter_count']==19
    assert set(calls)=={(interface,label) for interface in ('OO','Tab') for label in f.LABELS}
    comparison=f.compare_controls(yes,no)
    assert len(comparison['mapping_candidates'])==4
    assert not comparison['population_verified'] and not comparison['training_admitted']
    assert all(not row['persistence_verified'] for row in yes['diagnostic_candidates'])


@pytest.mark.parametrize('value',[None,'',0,1,[],{},'0','1'])
def test_non_booleans_cannot_become_false_native_evidence(value):
    report,_=observe(value)
    assert not any(row['observable_candidate'] for row in report['diagnostic_candidates'])


@pytest.mark.parametrize('invalid',[True,False,'true','false'])
def test_boolean_response_to_invalid_label_keeps_ambiguity(invalid):
    report,_=observe(False,invalid=invalid)
    assert not any(row['observable_candidate'] for row in report['diagnostic_candidates'])


def test_conflicting_native_interfaces_and_empty_assignment_keep_hold():
    report,_=observe(False,oo_override=True)
    assert all(row['conflicting_native_readbacks'] for row in report['diagnostic_candidates'])
    assert not any(row['observable_candidate'] for row in report['diagnostic_candidates'])
    report,_=observe(True)
    row=next(row for row in report['calls'] if row['method']=='BoundarySetup_GetBoundaryAssignment')
    row['raw_value']=[]
    assert not any(row['observable_candidate'] for row in f.evaluate_port(report))


def test_ownership_loss_aborts_without_attempting_remaining_getters():
    design,calls=native_fixture(True)
    observed=[]
    def guard():
        observed.append(1)
        if len(observed)==11:raise RuntimeError('Exact owner was lost')
    with pytest.raises(RuntimeError,match='owner was lost'):
        f.observe_port(design,design_name='Model',port_name='Floquet1',source_identity='a'*64,expected_modes=2,
                       source_requested_renormalize=True,assert_ownership=guard)
    assert len(calls)==1


def test_false_owner_callback_is_not_silently_treated_as_success():
    design,calls=native_fixture(True)
    with pytest.raises(RuntimeError,match='ownership assertion'):
        f.observe_port(design,design_name='Model',port_name='Floquet1',source_identity='a'*64,expected_modes=2,
                       source_requested_renormalize=True,assert_ownership=lambda:False)
    assert calls==[]


def test_identity_conflict_stops_before_property_access_and_malformed_reports_fail():
    design,calls=native_fixture(True)
    with pytest.raises(ValueError,match='identity differs'):
        f.observe_port(design,design_name='Different',port_name='Floquet1',source_identity='a'*64,expected_modes=2,
                       source_requested_renormalize=True,assert_ownership=lambda:None)
    assert calls==[]
    report,_=observe(True)
    report['calls'][-1]=copy.deepcopy(report['calls'][0])
    with pytest.raises(ValueError,match='assignment getter roster'):
        f.evaluate_port(report)


def project_source():
    return {'excitations': [
        {'id':'top','kind':'floquet_port','waveform':{'modes':2,'renormalize':True}},
        {'id':'bottom','kind':'floquet_port','waveform':{'modes':2,'renormalize':False}}]}


def project_plan(source):
    return f.plan_project(source, source_identity='a'*64, design_name='Model',
                          native_port_names={'top':'Floquet1','bottom':'Floquet2'})


def test_every_project_port_is_observed_and_retained_before_next_port():
    source=project_source(); plan=project_plan(source); retained=[]; reads=[]
    first,_=native_fixture(True)
    second,_=native_fixture(False,port_name='Floquet2')
    active={'design':first}
    def child(name):
        def port(port_name):
            reads.append((port_name,len(retained)))
            active['design']=first if port_name=='Floquet1' else second
            return active['design'].GetChildObject(name).GetChildObject(port_name)
        return SimpleNamespace(GetChildObject=port)
    design=SimpleNamespace(**{k:v for k,v in vars(first).items() if k not in {'GetChildObject','GetPropertyValue'}})
    design.GetChildObject=child
    design.GetPropertyValue=lambda *args:active['design'].GetPropertyValue(*args)
    def retain(report):
        retained.append(report)
        return {'test_receipt':len(retained),'synthetic_only':True}
    result=f.observe_project(design,source,plan,assert_ownership=lambda:True,retain_port=retain)
    assert reads==[('Floquet1',0),('Floquet2',1)]
    assert [r['source_port_id'] for r in retained]==['top','bottom']
    assert result['observed_port_count']==2 and result['port_getter_count']==38
    assert result['all_requested_ports_observed'] and not result['renormalization_persistence_verified']
    assert not result['training_admitted']
    assert all(r['source_simir_sha256']==plan['source_simir_sha256'] for r in retained)


@pytest.mark.parametrize('mutation', ['missing_flag','integer_flag','missing_modes','bool_modes','other_kind','duplicate_id'])
def test_project_plan_rejects_ambiguous_source_controls(mutation):
    source=project_source()
    if mutation=='missing_flag':del source['excitations'][0]['waveform']['renormalize']
    elif mutation=='integer_flag':source['excitations'][0]['waveform']['renormalize']=1
    elif mutation=='missing_modes':del source['excitations'][0]['waveform']['modes']
    elif mutation=='bool_modes':source['excitations'][0]['waveform']['modes']=True
    elif mutation=='other_kind':source['excitations'][0]['kind']='wave_port'
    else:source['excitations'][1]['id']='top'
    with pytest.raises(ValueError):project_plan(source)


def test_changed_source_or_incomplete_native_mapping_fails_before_native_access():
    source=project_source();plan=project_plan(source);source['excitations'][0]['waveform']['modes']=3
    with pytest.raises(ValueError,match='plan'):
        f.observe_project(None,source,plan,assert_ownership=lambda:True,retain_port=lambda r: {'fixture':True})
    for mapping in ({'top':'Floquet1'}, {'top':'Floquet1','bottom':'Floquet1'},
                    {'top':'Floquet1','bottom':'Floquet2','extra':'Floquet3'}):
        with pytest.raises(ValueError):
            f.plan_project(source,source_identity='a'*64,design_name='Model',native_port_names=mapping)


def test_retention_or_later_ownership_failure_does_not_read_next_port():
    source=project_source();plan=project_plan(source)
    design,calls=native_fixture(True)
    with pytest.raises(RuntimeError,match='retained port receipt'):
        f.observe_project(design,source,plan,assert_ownership=lambda:True,retain_port=lambda report:None)
    assert len(calls)==14
    retained=[];design,calls=native_fixture(True)
    def guard():
        if retained:raise RuntimeError('Owned project no longer available')
    def retain(report):
        retained.append(report);return {'synthetic_only':True}
    with pytest.raises(RuntimeError,match='no longer available'):
        f.observe_project(design,source,plan,assert_ownership=guard,retain_port=retain)
    assert len(retained)==1 and len(calls)==14


def saved_fixture(tmp_path):
    path=tmp_path/'model.aedt';path.write_bytes(b'synthetic-only native identity fixture')
    source=project_source();source['excitations']=source['excitations'][:1]
    plan=f.plan_project(source,source_identity='a'*64,design_name='Model',native_port_names={'top':'Floquet1'})
    design,calls=native_fixture(True);roster=[];actions=[]
    project=SimpleNamespace(GetName=lambda:'model',GetPath=lambda:str(tmp_path),GetDesign=lambda name:design)
    def open_project(value):
        assert value==str(path);actions.append('open');roster.append('model');return project
    def close(name):
        assert name=='model';actions.append('close');roster.clear()
    desktop=SimpleNamespace(GetProjectList=lambda:list(roster),OpenProject=open_project,CloseProject=close)
    return path,source,plan,desktop,project,roster,actions,calls


def inspect_saved(path,source,plan,desktop,**kwargs):
    return f.observe_saved_project(desktop,source,plan,project_path=path,
        expected_project_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        assert_ownership=kwargs.get('assert_ownership',lambda:True),
        retain_port=kwargs.get('retain_port',lambda r:{'synthetic_only':True}))


def test_saved_project_opens_once_retains_all_ports_and_closes_without_save(tmp_path):
    path,source,plan,desktop,project,roster,actions,calls=saved_fixture(tmp_path)
    result=inspect_saved(path,source,plan,desktop)
    assert actions==['open','close'] and not roster and len(calls)==14
    assert result['project_closed_without_save'] and result['primary_unchanged_after_close']


def test_saved_project_failure_closes_owned_project_but_never_unverified_identity(tmp_path):
    path,source,plan,desktop,project,roster,actions,calls=saved_fixture(tmp_path)
    with pytest.raises(RuntimeError,match='retained port receipt'):
        inspect_saved(path,source,plan,desktop,retain_port=lambda r:None)
    assert actions==['open','close'] and not roster
    actions.clear();project.GetName=lambda:'unrelated'
    with pytest.raises(RuntimeError,match='another identity'):
        inspect_saved(path,source,plan,desktop)
    assert actions==['open']


def test_stale_hash_existing_project_and_changed_primary_cannot_pass(tmp_path):
    path,source,plan,desktop,project,roster,actions,calls=saved_fixture(tmp_path)
    with pytest.raises(ValueError,match='hash'):
        f.observe_saved_project(desktop,source,plan,project_path=path,expected_project_sha256='0'*64,
                                assert_ownership=lambda:True,retain_port=lambda r:{'fixture':True})
    roster.append('unrelated')
    with pytest.raises(RuntimeError,match='empty caller-owned Desktop'):
        inspect_saved(path,source,plan,desktop)
    assert not actions
    roster.clear();close=desktop.CloseProject
    def corrupt(name):
        close(name);path.write_bytes(b'changed')
    desktop.CloseProject=corrupt
    with pytest.raises(RuntimeError,match='primary changed'):
        inspect_saved(path,source,plan,desktop)


def test_ownership_loss_after_open_does_not_invoke_cleanup(tmp_path):
    path,source,plan,desktop,project,roster,actions,calls=saved_fixture(tmp_path)
    def guard():
        if roster:raise RuntimeError('Lost native lease')
    with pytest.raises(RuntimeError,match='Lost native lease'):
        inspect_saved(path,source,plan,desktop,assert_ownership=guard)
    assert actions==['open'] and not calls
