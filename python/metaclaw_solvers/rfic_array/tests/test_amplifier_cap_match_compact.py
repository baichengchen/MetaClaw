"""Explicit combined policy, source regeneration only; no native dispatch."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import amplifier_cap_match as m,amplifier_matching_layout as layout
from metaclaw_solvers.rfic_array.tests.test_amplifier_cap_match import graph_and_input
from metaclaw_solvers.rfic_array.tests.test_amplifier_output_block import PDK,REPO
from metaclaw_solvers.rfic_array.tests.test_amplifier_matching_layout import request_fixture


def test_explicit_v2_changes_only_policy_identity_and_retains_all_circuit_leaves():
    seed,part=graph_and_input();old=m.topology(seed,part);before=deepcopy(old)
    new=m.topology(seed,part,compact_output=True)
    assert new['version']==m.COMPACT_VERSION!=m.VERSION
    assert dict(new,version=m.VERSION)==old and old==before
    assert m._deck(new)==m._deck(old)
    assert m._deck(new).count('\nac lin 1 ')==10


@pytest.mark.parametrize('value',[None,0,1,'true'])
def test_exact_new_policy_selector(value):
    with pytest.raises(ValueError):m.topology(*graph_and_input(),compact_output=value)


def test_selected_matching_requires_exact_new_version_and_policy():
    original,request=request_fixture()
    request['version']=m.COMPACT_VERSION;request['output_coupling_policy']=m.output.COMPACT_SIZING_VERSION
    request['topology']=m.topology(m.output.topology(original['topology'],request['output_block']),request['input_matching'],compact_output=True)
    assert layout.selected_change(original,request)==request['topology']
    for field,value in [('version',m.VERSION),('version','unknown'),('output_coupling_policy','estimated_only')]:
        bad=deepcopy(request);bad[field]=value
        with pytest.raises(ValueError):layout.selected_change(original,bad)


@pytest.mark.parametrize('mutation',['none','missing_sample','missing_drive','reorder','changed_reactance','old_small_cap'])
def test_combined_reader_uses_both_native_drives_at_all_five_samples(mutation):
    from metaclaw_solvers.rfic_array.tests.test_amplifier_compact_sizing import observation
    policy,loading=observation(5.391194601249565e-13 if mutation=='old_small_cap' else 540e-15)
    samples=[dict(frequency_hz=s['frequency_hz'],output_loading=s['independent_drives']) for s in loading['samples']]
    if mutation=='missing_sample':samples.pop()
    elif mutation=='missing_drive':samples[0]['output_loading'].pop()
    elif mutation=='reorder':samples.reverse()
    elif mutation=='changed_reactance':samples[0]['output_loading'][1]['series_impedance_ohm_ri'][1]*=.9
    if mutation in ('none','old_small_cap'):
        assert m._compact_constraint(policy,samples)['status']==('PASS' if mutation=='none' else 'NOT_MET')
    else:
        with pytest.raises(ValueError):m._compact_constraint(policy,samples)


def test_layout_refuses_actual_reader_not_met_before_any_geometry(tmp_path,monkeypatch):
    selected=tmp_path/'selected';seed=selected/'output_seed/source_diagnostic';seed.mkdir(parents=True)
    executable=tmp_path/'synthetic.exe';executable.write_bytes(b'synthetic nonexecutable boundary fixture')
    yaml_io.write_yaml(selected/'request.yaml',dict(version=m.COMPACT_VERSION,pdk_source=str(tmp_path)))
    yaml_io.write_yaml(seed/'request.yaml',dict(snapshots=[],command=[str(executable)]))
    witness=layout.base.reader._Witness();calls=[]
    monkeypatch.setattr(layout,'_source',lambda *args:({},{},witness,tmp_path,None,[]))
    monkeypatch.setattr(m.output,'_pcell_files',lambda *args:[])
    def observed(root):
        calls.append(root)
        return dict(native_output_loading_constraint={'status':'NOT_MET'})
    monkeypatch.setattr(m,'parse',observed)
    with pytest.raises(ValueError,match='loading constraint not met'):
        layout.build(tmp_path,tmp_path,selected,tmp_path/'new',pdk_source=tmp_path,artifact_id='not_met_test')
    assert calls==[selected] and not (tmp_path/'new').exists()


@pytest.fixture(scope='module')
def prepared(tmp_path_factory):
    task=Path((REPO/'tmp/rfic-codesign08/current-root.txt').read_text(encoding='utf-8').strip())
    old=yaml_io.read_yaml(task/'pa-two-stage-band-comparison-01/baseline/source_diagnostic/request.yaml')
    capsule=Path(next(r['original'] for r in old['snapshots'] if r['path']=='source/capsule.yaml')).parent
    model=Path(next(r['original'] for r in old['snapshots'] if r['path']=='models/cornerCAP.lib')).parent.parent
    out=tmp_path_factory.mktemp('combined_compact')/'prepared'
    m.prepare_compact_output(capsule,out,pdk_source=PDK,artifact_id='cq80_compact_policy_test',input_capacitance_f=80e-15,
        maximum_output_reactance_ohm=5.,model_root=model,executable=old['command'][0])
    return out


def test_actual_both_cells_and_exact_policy_reopen_without_native_claim(prepared):
    value=m.validate_prepared(prepared);policy=m.output.validate_compact_prepared(prepared/'output_seed')
    assert value['version']==m.COMPACT_VERSION and value['input_matching']['requested_f']==80e-15
    assert value['input_matching']['model_parameters']['w']==pytest.approx(7.24e-6,abs=1e-18)
    assert value['output_block']['model_parameters']['w']==pytest.approx(18.915e-6,abs=1e-18)
    assert value['output_block']==policy['recipe'] and policy['maximum_series_reactance_ohm']==5.
    assert value['temperature_c']==25. and value['reference_ohm']==[50.,50.]
    assert all(value[k] is False for k in ('physical_qualified','rf_qualified','adopted','native_dispatched'))
    with pytest.raises((ValueError,FileNotFoundError)):m.parse(prepared)


@pytest.mark.parametrize('mutation',['request_version','graph_version','policy_id','policy_estimate','model_text','missing_sidecar','legacy_sidecar'])
def test_new_policy_never_relabels_old_or_admits_unbound_sizing(prepared,mutation):
    req=prepared/'request.yaml';side=prepared/'output_seed'/m.output.COMPACT_SIZING_FILE
    paths=[req,side];old={p:p.read_bytes() for p in paths}
    try:
        if mutation=='missing_sidecar':side.unlink()
        elif mutation in ('policy_estimate','model_text'):
            value=yaml_io.read_yaml(side)
            if mutation=='policy_estimate':value['compact_estimate_f']*=1.01
            else:value['compact_source']['sources'][0]['text']+='\n* changed source\n'
            yaml_io.write_yaml(side,value,overwrite=True)
        else:
            value=yaml_io.read_yaml(req)
            if mutation=='graph_version':value['topology']['version']=m.VERSION
            elif mutation=='policy_id':value['output_coupling_policy']='pcell_estimate_only'
            else:
                value['version']=m.VERSION
                if mutation=='legacy_sidecar':value['topology']['version']=m.VERSION;value.pop('output_coupling_policy')
            yaml_io.write_yaml(req,value,overwrite=True)
        with pytest.raises((ValueError,FileNotFoundError)):m.validate_prepared(prepared)
    finally:
        for path,data in old.items():path.write_bytes(data)
