"""Synthetic source-calculator oracles plus optional actual retained-plan replay."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.design import instance_by_id
from metaclaw_solvers.rfic_array import amplifier_cq_sensitivity as subject
from metaclaw_solvers.rfic_array.tests.test_amplifier_two_stage import source,LOCAL
from metaclaw_solvers.rfic_array.tests.test_component_mapping import bound
from metaclaw_solvers.rfic_array import amplifier_two_stage as single


@pytest.fixture
def fixture(tmp_path,monkeypatch):
    project=bound('amplifier');reference=tmp_path/'reference';pdk=tmp_path/'SYNTHETIC_PDK';pdk.mkdir()
    (pdk/'ihp').mkdir();(pdk/'ihp/cmim_code.py').write_text('# Synthetic path identity only')
    (pdk/'sg13g2_tech.json').write_text(json.dumps({'techParams':{'grid':.005}}))
    controls={name:{'schema':subject.band.SCHEMA,'version':subject.band.VERSION,'case':name,
        'frequencies_hz':list(subject.band.FREQUENCIES),'physical_qualified':False,'adopted':False,
        'rf_requirement_evaluated':False,'continuous_band_verified':False,
        'source_geometry_artifact_id':'SYNTHETIC_'+name,
        'execution_receipt':{'ledger_receipt':{'id':'SYNTHETIC_EXEC_'+name}},
        'source_binding':{'design_revision_id':project['revision']['design_revision_id']},
        'sampled_minimum_matched_transducer_gain_db':19.,
        'topology':single.topology(source('baseline'),'baseline')}
        for name in ('baseline','capacitor_omitted_1k')}
    for name in controls:
        directory=reference/name/'source_diagnostic/source';directory.mkdir(parents=True)
        yaml_io.write_yaml(directory/'project.yaml',project)
        yaml_io.write_yaml(directory/'whitebox.yaml',{'components':[{'component_id':'pa_ch_00','devices':[
            {'local_id':'CQ','model_ref':'cap_cmim','pcell_ref':str(pdk/'ihp/cmim_code.py')}]}]})
        models=reference/name/'source_diagnostic/models';models.mkdir()
        (models/'SYNTHETIC.lib').write_bytes(b'SYNTHETIC model consistency only')
    # Synthetic mathematical area law, never process/domain qualification.
    def capacitance(side):return 40e-15*(side/5.1e-6)**2
    def sizing(path,c):
        side=round((5.1e-6*(c/40e-15)**.5)/5e-9)*5e-9
        return {'width_m':side,'length_m':side,'desired_f':c,'estimated_f':capacitance(side),
                'parameters':{'w':str(side),'l':str(side)},'extracted_f':None}
    monkeypatch.setattr(subject.band,'parse',lambda path:deepcopy(controls[Path(path).name]))
    monkeypatch.setattr(subject.cc,'validate_prepared',lambda path:{'command':['SYNTHETIC_NEVER_RUN'],
        'snapshots':[{'path':'models/SYNTHETIC.lib'}]})
    monkeypatch.setattr(subject.physical_components,'_pdk',lambda path:'SYNTHETIC_PDK')
    monkeypatch.setattr(subject.physical_components,'capacitor_parameters',sizing)
    original=subject.importlib.import_module
    monkeypatch.setattr(subject.importlib,'import_module',lambda name:SimpleNamespace(CbCapCalc=lambda mode,c,w,l,kind:capacitance(w))
        if name=='SYNTHETIC_PDK.ihp.utility_functions' else original(name))
    return reference,pdk,project,controls,sizing


def test_exact_adjacent_grid_pair_real_canonical_transactions_no_adoption(fixture):
    reference,pdk,project,_,_=fixture;before=deepcopy(project)
    value=subject.plan(reference,pdk_source=pdk)
    assert project==before
    assert value['original_requested_f']==40e-15 and value['source_grid_m']==5e-9
    assert [row['source_side_grid_index'] for row in value['cases']]==[1019,1021]
    assert value['physical_qualified'] is False and value['adopted'] is False and value['native_dispatched'] is False
    for row in value['cases']:
        assert len(row['transaction']['operations'])==1
        operation=row['transaction']['operations'][0]
        assert operation['entity_id']=='pa_ch_00' and operation['parameter']=='cq' and operation['scope']=='instance'
        assert row['project']['revision']['parent_revision_id']==project['revision']['design_revision_id']
        assert instance_by_id(row['project']['design'],'pa_ch_01')==instance_by_id(project['design'],'pa_ch_01')
        assert row['project']['system_spec']==project['system_spec']
        assert row['invalidation']['stale_products']


@pytest.mark.parametrize('defect',['grid','mismatched_control','different_project','source_dimension','out_of_bounds','snap_back'])
def test_source_controls_domain_and_sizing_fail_closed(fixture,monkeypatch,defect):
    reference,pdk,project,controls,sizing=fixture
    if defect=='grid':(pdk/'sg13g2_tech.json').write_text(json.dumps({'techParams':{'grid':.01}}))
    elif defect=='mismatched_control':controls['capacitor_omitted_1k']['source_binding']['design_revision_id']='other'
    elif defect=='different_project':
        value=deepcopy(project);value['project_id']='other'
        yaml_io.write_yaml(reference/'capacitor_omitted_1k/source_diagnostic/source/project.yaml',value,overwrite=True)
    elif defect=='source_dimension':
        leaf=next(x for x in controls['baseline']['topology']['leaves'] if x['id']=='XS1_CQ')
        leaf['source_tail']=['cap_cmim','w=5.2e-6','l=5.2e-6']
    elif defect=='out_of_bounds':
        monkeypatch.setattr(subject,'catalog',lambda kind:{'parameters':[{'parameter':'cq','minimum':40e-15,'maximum':60e-15}]})
    else:
        def broken(path,c):
            value=sizing(path,40e-15);value['desired_f']=c;return value
        monkeypatch.setattr(subject.physical_components,'capacitor_parameters',broken)
    with pytest.raises(ValueError):subject.plan(reference,pdk_source=pdk)


@pytest.mark.parametrize('defect',['wrong_case','wrong_schema','wrong_version','wrong_frequencies','qualified',
    'duplicate_execution','duplicate_artifact','changed_model','different_executable','missing_model'])
def test_actual_control_identity_and_model_agreement_required(fixture,monkeypatch,defect):
    reference,pdk,_,controls,_=fixture;row=controls['capacitor_omitted_1k']
    if defect=='wrong_case':row['case']='baseline'
    elif defect=='wrong_schema':row['schema']='other'
    elif defect=='wrong_version':row['version']='other'
    elif defect=='wrong_frequencies':row['frequencies_hz'][4]=60e9
    elif defect=='qualified':row['physical_qualified']=True
    elif defect=='duplicate_execution':row['execution_receipt']=deepcopy(controls['baseline']['execution_receipt'])
    elif defect=='duplicate_artifact':row['source_geometry_artifact_id']=controls['baseline']['source_geometry_artifact_id']
    elif defect=='changed_model':(reference/'capacitor_omitted_1k/source_diagnostic/models/SYNTHETIC.lib').write_bytes(b'different')
    elif defect=='missing_model':(reference/'capacitor_omitted_1k/source_diagnostic/models/SYNTHETIC.lib').unlink()
    elif defect=='different_executable':
        monkeypatch.setattr(subject.cc,'validate_prepared',lambda path:{'command':[str(Path(path).parent.name)],
            'snapshots':[{'path':'models/SYNTHETIC.lib'}]})
    with pytest.raises((ValueError,FileNotFoundError)):subject.plan(reference,pdk_source=pdk)


@pytest.mark.parametrize('field',['execution','artifact'])
def test_replacing_valid_control_identity_invalidates_frozen_plan(fixture,field):
    reference,pdk,_,controls,_=fixture;frozen=subject.plan(reference,pdk_source=pdk)
    root=reference.parent/'sensitivity';root.mkdir();yaml_io.write_yaml(root/'plan.yaml',frozen)
    if field=='execution':controls['capacitor_omitted_1k']['execution_receipt']['ledger_receipt']['id']='SYNTHETIC_REPLACEMENT'
    else:controls['capacitor_omitted_1k']['source_geometry_artifact_id']='SYNTHETIC_REPLACEMENT'
    with pytest.raises(ValueError,match='Measured controls'):subject.validate_prepared(root)


@pytest.mark.parametrize('defect',['other_cap','transistor','bias_fixture','new_leaf','ownership','connection','cq_side','duplicate_cq'])
def test_only_stage1_cq_dimensions_can_change(defect):
    a=single.topology(source('baseline'),'baseline');b=deepcopy(a)
    leaf=next(x for x in b['leaves'] if x['id']=='XS1_CQ')
    leaf['source_tail']=['cap_cmim','w=5.105e-6','l=5.105e-6']
    leaf['card']=' '.join([leaf['id'],*leaf['terminals'],*leaf['source_tail']])
    subject._compare_graph(a,b,5.105e-6)
    if defect=='other_cap':next(x for x in b['leaves'] if x['id']=='XC_INT')['source_tail'][-1]='l=8e-6'
    elif defect=='transistor':next(x for x in b['leaves'] if x['id']=='XS2_npn13G3')['source_tail'][-1]='Nx=9'
    elif defect=='bias_fixture':next(x for x in b['leaves'] if x['id']=='LS1_LQ')['source_tail'][-1]='2e-10'
    elif defect=='new_leaf':b['leaves'].append(deepcopy(b['leaves'][0]))
    elif defect=='ownership':leaf['ownership']='passive_em'
    elif defect=='connection':leaf['terminals'][0]='S2_MATCH'
    elif defect=='cq_side':leaf['source_tail'][-1]='l=5.11e-6'
    elif defect=='duplicate_cq':b['leaves'].append(deepcopy(leaf))
    with pytest.raises(ValueError):subject._compare_graph(a,b,5.105e-6)


def test_actual_retained_controls_and_local_source_pair_plan_only():
    reference=LOCAL.parent/'pa-two-stage-band-comparison-01'
    pdk=Path(__file__).resolve().parents[4]/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
    if not (reference/'baseline/execution.yaml').is_file() or not pdk.is_dir():pytest.skip('Actual local measured controls/PDK absent')
    value=subject.plan(reference,pdk_source=pdk)
    assert value['cases'][1]['source_side_grid_index']-value['cases'][0]['source_side_grid_index']==2
    assert value['controls']['baseline']['sampled_minimum_matched_transducer_gain_db']<20
    assert value['native_dispatched'] is False


def test_collector_keeps_controls_and_reports_local_difference_not_optimization(tmp_path,monkeypatch):
    plan={'cases':[{'side_m':5.095e-6},{'side_m':5.105e-6}],'reference_comparison':str(tmp_path/'reference')}
    monkeypatch.setattr(subject,'validate_prepared',lambda root:plan)
    def read(path):
        name=Path(path).parent.name if Path(path).name=='circuit' else Path(path).name
        gain={'lower':19.,'upper':19.01,'baseline':19.005,'capacitor_omitted_1k':18.99}[name]
        return {'samples':[{'matched_transducer_gain_db':gain} for _ in range(5)],'physical_qualified':False}
    monkeypatch.setattr(subject.band,'parse',read)
    result=subject.collect(tmp_path)
    assert set(result['controls'])=={'baseline','capacitor_omitted_1k'}
    assert result['finite_differences'][0]['finite_difference_gain_db_per_m']==pytest.approx(1e6)
    assert result['adopted'] is False and result['rf_requirement_evaluated'] is False
