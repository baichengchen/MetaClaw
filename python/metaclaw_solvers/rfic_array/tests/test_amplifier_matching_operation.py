"""Fresh matching ancestry lifetime at the actual paired admission boundary.

The original-source and native IO adapters are synthetic. Persisted records,
GDS comparison, pair/source/rule assertions and byte/membership witnesses are
production code. These checks are not native extraction or RF qualification.
"""
from copy import deepcopy
from pathlib import Path

import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import amplifier_matching_layout as subject
from metaclaw_solvers.rfic_array import amplifier_bias_feed as bias
from metaclaw_solvers.rfic_array import amplifier_interstage_route as interstage
from metaclaw_solvers.rfic_array.tests.test_amplifier_bias_feed_matching import matching_gate


def boundary(tmp_path,monkeypatch):
    import pya
    public_native=subject.inspect_native
    positive,readback,seed,actual,selected,rules=matching_gate(tmp_path,monkeypatch)
    common={name:tmp_path/name for name in ('development','original_readback','selected','pdk','route')}
    for root in common.values():root.mkdir()
    for root in common.values():(root/'source.bin').write_bytes(b'original-common-source')
    roster=[('pcell',common['pdk']/'source.bin')]
    paths=dict(source_root=str(common['development']),source_readback_root=str(common['original_readback']),
        selected_root=str(common['selected']),pdk_source=str(common['pdk']),route_root=str(common['route']))
    expected={};case_paths={};native_paths={};calls=[];during={}

    def layout(omitted):
        kl=pya.Layout();kl.dbu=.005;top=kl.create_cell(subject.base.source.TOP)
        leaf=kl.create_cell('unchanged_master')
        polygon=pya.Polygon(pya.Box(0,0,100,100));polygon.insert_hole(pya.Box(20,20,80,80))
        leaf.shapes(kl.layer(8,0)).insert(polygon)
        leaf.shapes(kl.layer(8,25)).insert(pya.Text('ORIGINAL',pya.Trans()))
        top.insert(pya.CellInstArray(leaf.cell_index(),pya.Trans(200,300)))
        if not omitted:top.shapes(kl.layer(19,0)).insert(pya.Box(500,500,520,520))
        return kl

    for value in actual.values():
        record=value['source'];record.update(paths,physical_qualified=False,rf_qualified=False,adopted=False)
        root=Path(value['observation']['source_root']);job=Path(value['observation']['native_root'])
        case='missing_via1' if record['omit_via1'] else 'positive'
        expected[record['omit_via1']]=deepcopy(record);case_paths[case]=root;native_paths[case]=job
        yaml_io.write_yaml(root/subject.FILE,record)
        (root/'intended.sp').write_text('\n'.join(r['card'] for r in record['topology']['leaves'])+'\n',encoding='utf-8',newline='\n')
        layout(record['omit_via1']).write(str(root/subject.GDS))
        yaml_io.write_yaml(readback/(case+'.yaml'),value,overwrite=True)

    original=dict(artifact_id='original_ten',source_binding=deepcopy(seed['source_binding']))
    rows={'positive':{'request_binding':{'geometry_artifact_id':'original_positive'}},
        'omitted_c_int':{'request_binding':{'geometry_artifact_id':'original_control'}}}

    def source(development,old_readback,route):
        assert (Path(development),Path(old_readback),Path(route))==(common['development'],common['original_readback'],common['route'])
        calls.append(('source',));witness=subject.base.reader._Witness()
        for root in common.values():witness.tree(root)
        if 'admission' in during:during['admission']()
        return deepcopy(original),deepcopy(rows),witness,common['route']/'source.bin',{'synthetic':'prior'},[]

    def render(development,old_readback,chosen,*,pdk_source,artifact_id,route_root,omit_via1,source_rule_spacing,source,_selected_reader=None):
        assert source_rule_spacing is True
        calls.append(('render',omit_via1));record=deepcopy(expected[omit_via1]);record['artifact_id']=artifact_id
        source[2].tree(common['pdk'])  # Production inherited readers revisit captured roots.
        if 'render' in during:during['render'](source[2])
        return record,deepcopy(source[0]),deepcopy(source[1]),source[2],layout(omit_via1)

    def native(job,root,verified):
        record,_,_,witness=verified;calls.append(('native',record['omit_via1']))
        witness.tree(job)
        value=deepcopy(actual[str(Path(job).resolve())])
        assert value['source']==record and Path(value['observation']['source_root'])==Path(root)
        if 'native' in during:during['native'](witness,value)
        return value

    monkeypatch.setattr(subject,'_source',source)
    monkeypatch.setattr(subject,'_render_inputs',render)
    monkeypatch.setattr(subject,'_inspect_native_current',native)
    monkeypatch.setattr(subject.match.output,'_pcell_files',lambda p:list(roster))
    return dict(positive=positive,readback=readback,common=common,roster=roster,expected=expected,
        actual=actual,case_paths=case_paths,native_paths=native_paths,calls=calls,during=during,layout=layout,
        public_native=public_native)


def test_combined_admission_reuses_only_common_ancestry_not_cases_or_native_results(tmp_path,monkeypatch):
    b=boundary(tmp_path,monkeypatch)
    parent,original,rows,witness,baseline=bias._admit_matching_pair(b['positive'],b['readback'])
    assert b['calls']==[('source',),('render',False),('render',False),('native',False),('render',True),('native',True)]
    assert parent==b['expected'][False] and original['artifact_id']=='original_ten'
    assert set(rows)=={'positive','omitted_c_int'}
    assert baseline==b['actual'][str(b['native_paths']['positive'])]['observation']
    assert {key:parent[key] for key in ('physical_qualified','rf_qualified','adopted')}=={
        'physical_qualified':False,'rf_qualified':False,'adopted':False}
    witness.current()


def test_actual_interstage_admit_uses_combined_pair_and_captured_profile(tmp_path,monkeypatch):
    b=boundary(tmp_path,monkeypatch);monkeypatch.setattr(interstage,'_endpoints',lambda p:None)
    value=interstage._admit(b['positive'],b['readback'])
    assert value[-1]=={'synthetic':True}
    assert sum(c[0]=='source' for c in b['calls'])==1
    assert sum(c[0]=='render' for c in b['calls'])==3
    assert sum(c[0]=='native' for c in b['calls'])==2


def test_combined_boundary_invokes_both_real_operation_native_reader_methods(tmp_path,monkeypatch):
    b=boundary(tmp_path,monkeypatch);seen=[];ordinary=subject._Operation.inspect_native
    def reader(operation,job,root):
        seen.append((Path(job),Path(root)));return ordinary(operation,job,root)
    monkeypatch.setattr(subject._Operation,'inspect_native',reader)
    bias._admit_matching_pair(b['positive'],b['readback'])
    assert seen==[(b['native_paths'][case],b['case_paths'][case]) for case in ('positive','missing_via1')]


@pytest.mark.parametrize('root_name',['development','original_readback','selected','pdk','route'])
@pytest.mark.parametrize('mutation',['bytes','member'])
def test_second_case_cannot_rebase_changed_common_input(tmp_path,monkeypatch,root_name,mutation):
    b=boundary(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match='closed'):
        with subject._operation(b['positive']) as operation:
            operation.verify(b['positive']);root=b['common'][root_name]
            if mutation=='bytes':(root/'source.bin').write_bytes(b'changed!-common-source')
            else:(root/'extra.bin').write_bytes(b'new member')
            with pytest.raises(ValueError):operation.verify(b['case_paths']['missing_via1'])
            assert operation._closed
            with pytest.raises(ValueError,match='closed'):operation.verify(b['positive'])
            # The failed context also rejects its exit check.


@pytest.mark.parametrize('field',['source_root','source_readback_root','selected_root','pdk_source','route_root'])
def test_other_case_ancestry_rejected_before_renderer(tmp_path,monkeypatch,field):
    b=boundary(tmp_path,monkeypatch);other=tmp_path/'unrelated';other.mkdir()
    root=b['case_paths']['missing_via1'];record=yaml_io.read_yaml(root/subject.FILE)
    record[field]=str(other);yaml_io.write_yaml(root/subject.FILE,record,overwrite=True)
    with pytest.raises(ValueError,match='exact admitted ancestry'):
        with subject._operation(b['positive']) as operation:operation.verify(root)
    assert b['calls']==[('source',)]


@pytest.mark.parametrize('mutation',['record','intent','hole','text','transform','via'])
def test_each_case_still_reconstructs_persisted_record_circuit_and_whole_gds(tmp_path,monkeypatch,mutation):
    import pya
    b=boundary(tmp_path,monkeypatch);root=b['case_paths']['missing_via1']
    if mutation=='record':
        value=yaml_io.read_yaml(root/subject.FILE);value['input_change']={'changed':True}
        yaml_io.write_yaml(root/subject.FILE,value,overwrite=True)
    elif mutation=='intent':(root/'intended.sp').write_text('* changed circuit\n',encoding='utf-8')
    else:
        kl=pya.Layout();kl.read(str(root/subject.GDS));top=kl.cell(subject.base.source.TOP);leaf=kl.cell('unchanged_master')
        if mutation=='hole':leaf.shapes(kl.layer(8,0)).clear();leaf.shapes(kl.layer(8,0)).insert(pya.Box(0,0,100,100))
        elif mutation=='text':leaf.shapes(kl.layer(8,25)).clear()
        elif mutation=='transform':next(top.each_inst()).trans=pya.Trans(201,300)
        else:top.shapes(kl.layer(19,0)).insert(pya.Box(500,500,520,520))
        kl.write(str(root/subject.GDS))
    with pytest.raises(ValueError):
        with subject._operation(b['positive']) as operation:operation.verify(root)
    assert b['calls']==[('source',),('render',True)]


def test_nested_process_reader_cannot_recapture_transient_added_member(tmp_path,monkeypatch):
    b=boundary(tmp_path,monkeypatch)
    def changed(witness):
        path=b['common']['pdk']/'new.bin';path.write_bytes(b'new')
        try:witness.tree(path.parent)
        finally:path.unlink()
    b['during']['render']=changed
    with pytest.raises(ValueError,match='tree changed'):
        with subject._operation(b['positive']) as operation:operation.verify(b['positive'])


def test_new_pcell_roster_cannot_become_a_fresh_baseline(tmp_path,monkeypatch):
    b=boundary(tmp_path,monkeypatch);outside=tmp_path/'outside.bin';outside.write_bytes(b'outside')
    with pytest.raises(ValueError,match='PCell source membership'):
        with subject._operation(b['positive']) as operation:
            operation.verify(b['positive']);b['roster'].append(('new',outside));operation.verify(b['positive'])


def test_case_artifact_cannot_reuse_positive_identity(tmp_path,monkeypatch):
    b=boundary(tmp_path,monkeypatch);control=b['case_paths']['missing_via1']
    row=yaml_io.read_yaml(control/subject.FILE);row['artifact_id']=b['expected'][False]['artifact_id']
    yaml_io.write_yaml(control/subject.FILE,row,overwrite=True)
    with pytest.raises(ValueError,match='Independent matching case artifact'):
        with subject._operation(b['positive']) as operation:
            operation.verify(b['positive']);operation.verify(control)


def test_returned_records_cannot_modify_private_source_or_other_case(tmp_path,monkeypatch):
    b=boundary(tmp_path,monkeypatch)
    with subject._operation(b['positive']) as operation:
        first=operation.verify(b['positive']);first['topology']['leaves'].clear()
        native=operation.inspect_native(b['native_paths']['positive'],b['positive'])
        native['source']['input_change']={'caller_mutation':True}
        assert operation.verify(b['positive'])==b['expected'][False]
        assert operation.verify(b['case_paths']['missing_via1'])==b['expected'][True]


def test_missing_native_output_closes_operation_without_publishing_a_report(tmp_path,monkeypatch):
    b=boundary(tmp_path,monkeypatch)
    def unavailable(*args):raise FileNotFoundError('synthetic missing saved database')
    monkeypatch.setattr(subject,'_inspect_native_current',unavailable)
    with pytest.raises(FileNotFoundError,match='saved database'):
        with subject._operation(b['positive']) as operation:
            operation.inspect_native(b['native_paths']['positive'],b['positive'])
    assert operation._closed
    with pytest.raises(ValueError,match='closed'):operation.verify(b['positive'])


def test_bootstrap_source_change_during_long_admission_cannot_become_baseline(tmp_path,monkeypatch):
    b=boundary(tmp_path,monkeypatch)
    b['during']['admission']=lambda:(b['positive']/subject.GDS).write_bytes(b'changed')
    with pytest.raises(ValueError,match='bytes changed'):subject._Operation(b['positive'])
    assert b['calls']==[('source',)]


def test_transient_discovery_record_is_compared_to_captured_original(tmp_path,monkeypatch):
    b=boundary(tmp_path,monkeypatch);root=b['case_paths']['missing_via1'];path=root/subject.FILE
    raw=path.read_bytes();ordinary=yaml_io.read_yaml
    def transient(value,*args,**kwargs):
        if Path(value)!=path:return ordinary(value,*args,**kwargs)
        record=ordinary(value,*args,**kwargs);record['input_change']={'transient':True}
        yaml_io.write_yaml(path,record,overwrite=True)
        try:return ordinary(path,*args,**kwargs)
        finally:path.write_bytes(raw)
    monkeypatch.setattr(subject.yaml_io,'read_yaml',transient)
    with pytest.raises(ValueError,match='source/intent changed'):
        with subject._operation(b['positive']) as operation:operation.verify(root)
    assert path.read_bytes()==raw


@pytest.mark.parametrize('mutation',['report','identity','profile','source_bytes','native_member'])
def test_native_pair_assertions_and_currentness_remain_independent(tmp_path,monkeypatch,mutation):
    b=boundary(tmp_path,monkeypatch)
    def change(witness,value):
        if mutation=='report':value['summary']['expected_topology_observed']=False
        elif mutation=='identity':value['observation']['request_binding']['attempt_id']='unbound'
        elif mutation=='profile':value['source']['selected_execution_receipt']={'wrong':'source'}
        elif mutation=='source_bytes':(b['common']['development']/'source.bin').write_bytes(b'changed!-common-source')
        else:(Path(value['observation']['native_root'])/'new.bin').write_bytes(b'new')
    b['during']['native']=change
    with pytest.raises(ValueError):bias._admit_matching_pair(b['positive'],b['readback'])
    assert b['calls'][:4]==[('source',),('render',False),('render',False),('native',False)]


def test_close_and_cancellation_forbid_reuse_and_fresh_entry_readmits(tmp_path,monkeypatch):
    b=boundary(tmp_path,monkeypatch);cancelled=[False]
    with pytest.raises(KeyboardInterrupt,match='cancelled'):
        with subject._operation(b['positive'],cancelled=lambda:cancelled[0]) as operation:
            operation.verify(b['positive']);cancelled[0]=True;operation.verify(b['positive'])
    for action in (lambda:operation.check(),lambda:operation.verify(b['positive']),
            lambda:operation.inspect_native(b['native_paths']['positive'],b['positive'])):
        with pytest.raises(ValueError,match='closed'):action()
    cancelled[0]=False
    with subject._operation(b['positive']) as fresh:fresh.verify(b['positive'])
    assert sum(c[0]=='source' for c in b['calls'])==2
    with pytest.raises(TypeError):subject._operation(b['positive'],admitted={})


def test_public_source_and_native_entrypoints_still_open_fresh_admissions(tmp_path,monkeypatch):
    b=boundary(tmp_path,monkeypatch)
    assert subject.verify(b['positive'])==subject.verify(b['positive'])
    # matching_gate mocks the public native reader; restore its production wrapper.
    monkeypatch.setattr(subject,'inspect_native',b['public_native'])
    first=subject.inspect_native(b['native_paths']['positive'],b['positive'])
    second=subject.inspect_native(b['native_paths']['positive'],b['positive'])
    assert first==second and sum(c[0]=='source' for c in b['calls'])==4


@pytest.mark.parametrize('present',[False,True],ids=['absent','present_but_uncaptured'])
def test_captured_yaml_requires_prior_membership_without_disk_fallback(tmp_path,monkeypatch,present):
    path=tmp_path/'control.yaml';witness=subject.base.reader._Witness()
    if present:path.write_bytes(b'control: true\n')
    def forbidden(*args,**kwargs):raise AssertionError('Uncaptured YAML reached disk or a parser')
    monkeypatch.setattr(Path,'read_bytes',forbidden)
    monkeypatch.setattr(Path,'read_text',forbidden)
    monkeypatch.setattr(subject.yaml_io,'read_yaml',forbidden)
    monkeypatch.setattr(subject.yaml_io,'loads',forbidden)
    with pytest.raises(ValueError,match='Matching evidence must already be captured'):
        subject._captured_yaml(witness,path)
    assert witness.files=={} and witness.trees=={} and witness.size==0

