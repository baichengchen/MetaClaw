"""Canonical additive447 boundaries; existing low readers are explicitly synthetic.

No fixture asserts an actual parent70/81 result. Root runs this and retained
canonical435 suites serially; this module never promotes source files.
"""
from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array.tests import test_amplifier_bias_access as bias_fixture
from metaclaw_solvers.rfic_array.tests import test_channel_pa_access_source as access_fixture
from metaclaw_solvers.rfic_array.tests import test_channel_pa_assembly as assembly_fixture
from metaclaw_solvers.rfic_array.tests import test_channel_pa_native as native_fixture


from metaclaw_solvers.rfic_array import channel_pa_source as source
from metaclaw_solvers.rfic_array import channel_pa_assembly as assembly
from metaclaw_solvers.rfic_array import channel_pa_native as native


def admitted(tmp_path,monkeypatch):
    owner,root,saved,rules,actual,calls=bias_fixture.admission_fixture(tmp_path,monkeypatch)
    (root/'intended.sp').write_bytes(b'* Synthetic full retained eleven circuit\r\n')
    terminal=dict(id=source.access.SOURCE,device_id='pa_ch_00.XS1_CQ',terminal='PLUS',layer='TopMetal1',gds_layer=126,datatype=2,
        polygon_um=[[0.,0.],[1.,0.],[1.,1.],[0.,1.]],holes_um=[],circuit_binding={'pin':'PLUS','net':'RF_IN'})
    landing=dict(terminal,id=source.access.LANDING,datatype=0,is_wave_port=False)
    emitter=dict(schema=source.first.emitter.PAIR_SCHEMA,version=source.first.emitter.PAIR_VERSION,
        plan=dict(schema=source.first.emitter.PAIR_SCHEMA,version=source.first.emitter.PAIR_VERSION,
            open_stage=None,conductor_open=False,parts=[dict(stage=i,conductor_open=False,status='screened_local_emitter_access',landing={'id':f'emitter{i}'}) for i in (1,2)]))
    matching=dict(current_primitives={'terminals':[terminal]},capacitor={'terminals':[]},prior_routes=emitter,
        plan={'external_face':dict(landing,id='output')},unimplemented_fixture_leaves=[{'id':'unimplemented_source_fixture'}])
    access_record=dict(schema=source.access.SCHEMA,version=source.access.VERSION,plan={'landing':landing},
        parent={'parent':{'parent':{'parent':{'parent':matching}}}})
    for row in actual.values():
        row['source'].update(schema=source.feedback.SCHEMA,version=source.feedback.VERSION,expected_device_count=11,parent=deepcopy(access_record))
        row['source']['plan']['status']='screened_c13_branches'
        row['observation']['request_binding']['geometry_artifact_id']=row['source']['artifact_id']
        yaml_io.write_yaml(saved/(row['source']['case']+'.yaml'),row,overwrite=True)
    owner._original={'synthetic_original':True};entered=[]
    @contextmanager
    def current(root_arg,*,cancelled=None):
        assert root_arg==root;entered.append(root_arg)
        # This seam replaces only upstream ancestry. Actual three-case admission
        # below still rereads native reports, independent cuts and selected rules.
        witness=source.access.base.reader._Witness();witness.tree(root);owner._witness=witness
        def check():
            if cancelled and cancelled():raise InterruptedError('cancelled')
            witness.current()
        owner.check=check
        yield owner
        check()
    monkeypatch.setattr(source.feedback,'_record_operation',current)
    return owner,root,saved,rules,actual,calls,entered


def open447(owner,root,saved,**kw):
    return source._input_feedback_source(root,saved,source_binding={'design_revision_id':'r8'},profile=owner._profile,**kw)


def test_current447_consumes_three_actual_admission_readers_and_keeps_whole_bytes(tmp_path,monkeypatch):
    owner,root,saved,_,actual,calls,entered=admitted(tmp_path,monkeypatch)
    with open447(owner,root,saved) as imported:
        value=imported.snapshot()
        assert set(value['native_readbacks'])==set(source.feedback.CASES)
        assert len(calls)==3 and entered==[root]
        assert value['gds_bytes']==(root/source.feedback.GDS).read_bytes()
        assert value['intended_circuit_bytes']==(root/'intended.sp').read_bytes()
        assert value['source']==actual[str(tmp_path/'native_positive')]['source']
        assert value['interfaces']['rf_input_finite_face']==value['source']['parent']['plan']['landing']
        assert len(value['interfaces']['emitter_finite_faces'])==2
        assert value['interfaces']['external_bias_supply_faces']==[] and value['interfaces']['wave_ports']==[]
        assert value['physical_qualified'] is value['rf_qualified'] is value['body_domain_qualified'] is False
        value['source']['artifact_id']='caller edit'
        assert imported.snapshot()['source']['artifact_id']=='positive'
    with pytest.raises(ValueError,match='closed'):imported.snapshot()


@pytest.mark.parametrize('change',['missing_plus','missing_minus','nonce','wrong_cut','false_branch','foreign_artifact','version','grid','binding','profile','rule','source_bytes','member','cancel'])
def test_current447_cannot_alias_435_failed_control_or_stale_source(change,tmp_path,monkeypatch):
    owner,root,saved,rules,actual,_,_=admitted(tmp_path,monkeypatch)
    with open447(owner,root,saved) as imported:assert imported.snapshot()['source']['version']==source.feedback.VERSION
    row=actual[str(tmp_path/'native_missing_minus_via1')]
    if change.startswith('missing_'):(saved/(change+'_via1.yaml')).unlink()
    elif change in ('nonce','wrong_cut','false_branch','foreign_artifact'):
        if change=='nonce':row['observation']['request_binding']['nonce']='positive_nonce'
        elif change=='wrong_cut':row['source']['plan']['omitted_polygons'][0]['outer_um'][0][0]+=.005
        elif change=='false_branch':row['summary']['branch_same_saved_net']['minus']=True
        else:row['observation']['request_binding']['geometry_artifact_id']='unrelated_bias'
        yaml_io.write_yaml(saved/'missing_minus_via1.yaml',row,overwrite=True)
    elif change in ('version','grid'):
        for row in actual.values():
            row['source']['version' if change=='version' else 'dbu_um']=source.access.VERSION if change=='version' else .001
            yaml_io.write_yaml(saved/(row['source']['case']+'.yaml'),row,overwrite=True)
    elif change=='rule':
        plan=yaml_io.read_yaml(rules/'process-rule-plan.yaml');plan['source_layout']=str(saved/'missing_plus_via1.yaml');yaml_io.write_yaml(rules/'process-rule-plan.yaml',plan,overwrite=True)
    cancelled=[False]
    options={'source_binding':{'design_revision_id':'other' if change=='binding' else 'r8'},'profile':{'profile_id':'foreign'} if change=='profile' else owner._profile,'cancelled':lambda:cancelled[0]}
    with pytest.raises((ValueError,FileNotFoundError,InterruptedError)):
        with source._input_feedback_source(root,saved,**options) as imported:
            imported.snapshot()
            if change=='source_bytes':(root/source.feedback.GDS).write_bytes(b'x'*(root/source.feedback.GDS).stat().st_size)
            elif change=='member':(root/'foreign.txt').write_bytes(b'new')
            elif change=='cancel':cancelled[0]=True
            imported.snapshot()


def test_legacy435_source_import_remains_unchanged(tmp_path,monkeypatch):
    monkeypatch.setattr(access_fixture,'subject',source)
    access_fixture.test_current_access_import_exposes_exact_landing_and_prior_faces_after_both_readers(tmp_path,monkeypatch)


@pytest.mark.parametrize('lineage,version',[('input_access_v1',assembly.VERSION),('stage1_c13_v1',assembly.CURRENT_VERSION)])
def test_assembly_explicit_lineage_selects_only_corresponding_admission(lineage,version,tmp_path,monkeypatch):
    monkeypatch.setattr(assembly_fixture,'subject',assembly)
    p,paths,calls,seen,_,_,_=assembly_fixture.admission_fixture(tmp_path,monkeypatch)
    old=source._input_access_source
    @contextmanager
    def current(*a,**k):
        calls.append('admit447')
        with old(*a,**k) as admitted:yield admitted
    monkeypatch.setattr(source,'_input_feedback_source',current)
    with assembly._operation(**paths,pa_lineage=lineage) as op:assert op._version==version
    assert ('admit447' in calls)==(lineage=='stage1_c13_v1')
    assert calls[:3]==['verify70','native70','rules70']


@pytest.mark.parametrize('lineage',[None,True,'latest','stage1_c13_v2'])
def test_unknown_lineage_rejects_before_parent_io(lineage):
    with pytest.raises(ValueError,match='lineage'):
        with assembly._operation(parent_root=None,parent_native=None,parent_readback=None,parent_rules=None,pa_root=None,pa_readback=None,pa_lineage=lineage):pass


def native447(case):
    args=list(native_fixture.native_fixture(case));record,_,pa_report,_,_=args
    record['version']=assembly.CURRENT_VERSION;record['source_artifacts']=['parent70','feedback447']
    pa_report['request_binding']['geometry_artifact_id']='feedback447'
    record['pa_route_queries']=[]
    for i,row in enumerate(pa_report['native_contact_regions'][:9]):
        p=row['polygons'][0]
        record['pa_route_queries'].append(dict(query=dict(id='current_route_'+str(i),symbol=row['native_layer_symbol'],
            outer_um=[[v*.001 for v in xy] for xy in p['outer_dbu']],holes_um=[[[v*.001 for v in xy] for xy in hole] for hole in p['holes_dbu']]),source_native_net=row['net_id']))
    return args


@pytest.mark.parametrize('case',assembly.CASES)
def test_current447_native_whole81_disjoint_association_and_current_route_support(case):
    args=native447(case);value=native.assess_native(*args)
    assert value['expected_topology_observed'] is True and value['phase_to_pa_same_saved_net'] is (case=='positive')
    assert len(value['current_pa_route_support'])==9
    assert value['physical_qualified'] is value['rf_qualified'] is value['body_domain_qualified'] is False


@pytest.mark.parametrize('change',['missing','wrong_net','polygon','hole','unknown_symbol','version','source_binding'])
def test_current447_native_material_or_identity_cannot_hide_behind_counts(change):
    args=native447('positive');assert native.assess_native(*args)['expected_topology_observed']
    record,parent,pa_report,current,oracle=args
    if change=='missing':record['pa_route_queries']=[]
    elif change=='wrong_net':record['pa_route_queries'][0]['source_native_net']='other'
    elif change=='polygon':record['pa_route_queries'][0]['query']['outer_um'][0][0]-=.005
    elif change=='hole':
        # Remove real filled source material from the saved current region.
        current['native_regions'][4]['polygons'][0]['holes_dbu']=[[[10100,100],[10200,100],[10200,200],[10100,200]]]
    elif change=='unknown_symbol':record['pa_route_queries'][0]['query']['symbol']='invented_layer'
    elif change=='version':record['version']='latest'
    else:record['source_request_bindings'][1]=deepcopy(record['source_request_bindings'][1]);record['source_request_bindings'][1]['geometry_artifact_id']='old435'
    assert native.assess_native(*args)['expected_topology_observed'] is False


def test_current447_oracle_uses_exact_new_producer_and_rejects_older_alias(monkeypatch):
    record,_,_,_,oracle=native447('positive');old=deepcopy(oracle);old['source_dbu_um']=.005
    for device in old['devices']:device['source_bbox_dbu']=[v//5 for v in device['source_bbox_dbu']]
    snapshot={'source':dict(schema=source.feedback.SCHEMA,version=source.feedback.VERSION,case='positive',artifact_id='feedback447')}
    owner=SimpleNamespace(snapshot=snapshot,pa=SimpleNamespace(_owner=SimpleNamespace(_original={'synthetic':True})))
    called=[]
    monkeypatch.setattr(native.feedback,'_expectation',lambda *a:(called.append('447') or {'primitives':deepcopy(old)}))
    result=native._oracle(owner,record);assert called==['447'] and result['source_dbu_um']==.001
    snapshot['source']['version']=source.access.VERSION
    with pytest.raises(ValueError,match='current447'):native._oracle(owner,record)


def test_old_native81_reader_remains_unchanged():
    args=native_fixture.native_fixture();value=native.assess_native(*args)
    assert value['expected_topology_observed'] and 'current_pa_route_support' not in value



def query_fixture(monkeypatch):
    def q(name):
        return dict(id=name,symbol='metal1_con',outer_um=[[0.,0.],[1.,0.],[1.,1.],[0.,1.]],holes_um=[],expected_endpoint='source.pin')
    groups=[[q('stage1')],[q('input_access')],[q('retained_matching')]]
    observe=lambda rows:[dict(query=deepcopy(v),support=dict(status='FULL_POLYGON_SINGLE_NATIVE_NET',net_ids=['saved_'+v['id']])) for v in rows]
    record=dict(schema=source.feedback.SCHEMA,version=source.feedback.VERSION,case='positive',artifact_id='current447',plan={'native_queries':groups[0]})
    report=dict(request_binding={'geometry_artifact_id':'current447'},route_observations=observe(groups[0]),
        input_access_observations=observe(groups[1]),retained_route_observations=observe(groups[2]))
    monkeypatch.setattr(source.feedback,'_prior_plans',lambda r:[('input_access_observations',{'native_queries':groups[1]})])
    monkeypatch.setattr(source.feedback,'_retained_route_queries',lambda r:groups[2])
    return record,report,groups


@pytest.mark.parametrize('mutation',['identity','missing_current','missing_prior','missing_retained','polygon','split','unknown','empty_net'])
def test_current_route_author_keeps_each_source_query_and_saved_net(mutation,monkeypatch):
    record,report,groups=query_fixture(monkeypatch)
    before=deepcopy((record,report));rows=assembly._current_pa_queries(record,report)
    assert [r['query'] for r in rows]==[q for group in groups for q in group]
    rows[0]['query']['outer_um'][0][0]=9
    assert (record,report)==before
    if mutation=='identity':report['request_binding']['geometry_artifact_id']='older435'
    elif mutation=='missing_current':report['route_observations']=[]
    elif mutation=='missing_prior':report['input_access_observations']=[]
    elif mutation=='missing_retained':report['retained_route_observations']=[]
    elif mutation=='polygon':report['route_observations'][0]['query']['outer_um'][0][0]=.005
    elif mutation=='split':report['route_observations'][0]['support']['net_ids'].append('other')
    elif mutation=='unknown':report['route_observations'][0]['support']['status']='UNKNOWN'
    else:report['route_observations'][0]['support']['net_ids']=['']
    with pytest.raises(ValueError):assembly._current_pa_queries(record,report)


@pytest.mark.parametrize('mutation',['version','mask','text','circuit'])
def test_current_version_publication_reopens_whole_source_without_legacy_alias(mutation,tmp_path,monkeypatch):
    monkeypatch.setattr(assembly_fixture,'subject',assembly)
    op,_=assembly_fixture.writer(tmp_path,monkeypatch)
    op._version=assembly.CURRENT_VERSION;render=op._render
    def current(artifact,case):
        kl,record,masks,circuit,original=render(artifact,case)
        record['version']=assembly.CURRENT_VERSION
        record['pa_route_queries']=[{'query':{'id':'independently-tested-above'},'source_native_net':'saved'}]
        return kl,record,masks,circuit,original
    monkeypatch.setattr(op,'_render',current)
    out=tmp_path/'current447';record=op.build(out,artifact_id='new447')
    assert op.verify(out)==record and record['version']==assembly.CURRENT_VERSION
    if mutation=='version':yaml_io.write_yaml(out/assembly.FILE,dict(record,version=assembly.VERSION),overwrite=True)
    elif mutation=='circuit':(out/'original-pa.sp').write_bytes(b'other source')
    else:
        import pya
        kl=assembly.pya_layout(out/assembly.GDS);cell=kl.cell('complete_original')
        if mutation=='mask':cell.shapes(kl.layer(126,0)).insert(pya.Box(200,200,800,800))
        else:cell.shapes(kl.layer(126,25)).clear()
        kl.write(str(out/assembly.GDS))
    with pytest.raises(ValueError):op.verify(out)
