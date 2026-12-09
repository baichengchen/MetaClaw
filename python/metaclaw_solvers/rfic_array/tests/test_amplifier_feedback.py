"""Synthetic transport records only; no native solver or scientific admission.

The deck checks use the production compiler to exercise file consistency, not
execution authentication. Actual campaign replay is a separate root-owned check.
"""
from copy import deepcopy

import pytest

from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_amplifier import native_boundary, study60
from metaclaw_solvers.rfic_amplifier.source_model import MODEL_REVISION
from metaclaw_solvers.rfic_array import amplifier, amplifier_feedback as feedback
from metaclaw_solvers.rfic_array import component_campaign as campaign


FREQUENCIES = [59e9, 60e9, 61e9]


def specimen(cq=40., identity='candidate_0000', *, gain=10., mu=.8):
    parameters=dict(cq_ff=cq,lq_ph=100.,vcc_v=1.4,vbias_v=1.1)
    analysis={'kind':'small_signal','frequencies_hz':FREQUENCIES.copy()}
    request={'component':'amplifier','component_id':'pa_ch_00','parameters':parameters.copy(),
             'architecture':'monolithic_on_die','design_revision_id':'rev_0008','analysis':analysis}
    metrics=[]
    for name,unit,value in [('amplifier.transducer_gain_db','dB',gain),('amplifier.mu','1',mu),
                            ('amplifier.mu_prime','1',.75)]:
        for index,f in enumerate(FREQUENCIES):
            metrics.append({'metric_id':name,'value':{'value':value+index*.01,'unit':unit},
                'validity':'valid','evidence_domain':'device_circuit','conditions':{
                    'frequency_hz':f,'analysis':'small_signal','temperature_C':27.,'corner':'hbt_typ',
                    'reference_impedance_ohm':50.,'source_load':'matched 50 ohm'}})
    result={'job_state':'succeeded','component':{'component_id':'pa_ch_00'},
            'architecture':'monolithic_on_die','design_revision_id':'rev_0008','parameters':parameters.copy(),
            'analysis_plan':{'adapter_revision':amplifier.REVISION,'analysis':deepcopy(analysis)},
            'execution':{'model_revision':MODEL_REVISION,'model_binding':None},
            'metrics':metrics,'operating_point':{'fixture_label':'SYNTHETIC_TRANSPORT_NOT_NATIVE'},
            'evidence':{'domain':'device_circuit','physical_qualified':False,'model_limits_passed':True,
                        'model_limit_violations':[]},
            'network':{'frequencies_hz':FREQUENCIES.copy(),'port_order':['rf_in','rf_out'],
                'reference_impedance_ohm':[50.,50.],'wave_definition':'rms_real_reference_power',
                'phasor_convention':'exp(+j omega t), RMS, current into component',
                'matrix_index_order':'S[frequency, outgoing_port, incident_port]',
                's':[[[{'re':.1,'im':0.},{'re':.02,'im':0.}],
                      [{'re':3.,'im':0.},{'re':.2,'im':0.}]] for _ in FREQUENCIES]}}
    return {'candidate_id':identity,'status':'completed','parameters':parameters,'result':result,
            'attempts':[{'status':'completed','request':request,'run_path':identity+'/amplifier',
                         'result_path':identity+'/amplifier-result.yaml'}]}


def report(*points):
    return {'component_kind':'amplifier','request':{
        'campaign_id':'synthetic_feedback_transport','component_id':'pa_ch_00','frequencies_hz':FREQUENCIES.copy(),
        'constraints':[{'metric_id':name,'unit':unit,'comparator':'ge','target':target,'scale':1.}
            for name,unit,target in [('amplifier.transducer_gain_db','dB',20.),('amplifier.mu','1',1.),
                                    ('amplifier.mu_prime','1',1.)]]},'candidates':list(points)}


def retain_decks(root, value):
    for point in value['candidates']:
        path=root/point['attempts'][0]['run_path']/'circuit.cir'
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(native_boundary.compile_reference_deck(
            study60.proposal_fixture(point['parameters']),FREQUENCIES),encoding='ascii')
        yaml_io.write_yaml(root/point['attempts'][0]['result_path'],point['result'])


def test_frozen_deficits_distinct_point_secants_without_new_proposal():
    value=report(specimen(),specimen(45.,'candidate_0001',gain=11.,mu=.79))
    before=deepcopy(value)
    result=feedback.diagnose_campaign(value)
    assert value==before
    assert result['constraint_source']==value['request']['constraints']
    constraint=result['candidate_diagnostics'][0]['constraints'][0]
    assert constraint['target']==20. and constraint['deficit']==10.
    assert constraint['limiting_frequency_hz']==59e9
    pair=result['sensitivities'][0]
    assert pair['parameter']=='cq_ff' and pair['delta_parameter']==5.
    gain=next(s for s in pair['samples'] if s['metric_id']=='amplifier.transducer_gain_db')
    assert gain['secant']==pytest.approx(.2) and gain['unit']=='dB/fF'
    assert not result['findings']  # No source-file claim from manual transport records.
    assert result['native_launches']==result['model_calls']==0
    assert yaml_io.loads(yaml_io.dumps(result))==result
    assert result['next_actions'][0]['status']=='unsupported'
    assert not result['physical_qualified'] and not result['rf_qualified']


@pytest.mark.parametrize('difference',['temperature','model','corner','frequency','other_parameter'])
def test_mixed_conditions_never_manufacture_sensitivity(difference):
    a,b=specimen(),specimen(45.,'candidate_0001')
    if difference in ('temperature','corner'):
        key,new=('temperature_C',25.) if difference=='temperature' else ('corner','hbt_fast')
        for metric in b['result']['metrics']:metric['conditions'][key]=new
    elif difference=='model':b['result']['execution']['model_revision']='SYNTHETIC_OTHER_MODEL'
    elif difference=='frequency':b['result']['network']['frequencies_hz'][0]=58e9
    else:
        for params in (b['parameters'],b['result']['parameters'],b['attempts'][0]['request']['parameters']):
            params['vcc_v']=1.45
    result=feedback.diagnose_campaign(report(a,b))
    assert result['sensitivities']==[]


def test_repeated_point_does_not_get_a_derivative_or_hide_later_distinct_point():
    value=report(specimen(),specimen(40.,'candidate_0001'),specimen(45.,'candidate_0002'))
    result=feedback.diagnose_campaign(value)
    assert len(result['sensitivities'])==1
    assert result['excluded_pairs'][0]['candidate_ids']==['candidate_0000','candidate_0001']
    assert result['sensitivities'][0]['candidate_ids']==['candidate_0000','candidate_0002']


@pytest.mark.parametrize('mutation',['model_limits','undefined','bounds','revision','parameters','metric_units'])
def test_invalid_point_has_no_sensitivity(mutation):
    point=specimen(45.,'candidate_0001')
    if mutation=='model_limits':point['result']['evidence']['model_limits_passed']=False
    elif mutation=='undefined':point['result']['metrics'][3]['value']['value']=None
    elif mutation=='bounds':
        for params in (point['parameters'],point['result']['parameters'],point['attempts'][0]['request']['parameters']):params['cq_ff']=1000.
    elif mutation=='revision':point['result']['design_revision_id']='rev_0009'
    elif mutation=='parameters':point['attempts'][0]['request']['parameters']['cq_ff']=44.
    else:point['result']['metrics'][0]['value']['unit']='W'
    result=feedback.diagnose_campaign(report(specimen(),point))
    assert result['candidate_diagnostics'][1]['status']=='unavailable'
    assert not result['sensitivities']


def test_source_bound_fixture_explains_worst_mu_not_an_oscillation_claim(tmp_path):
    value=report(specimen(),specimen(45.,'candidate_0001',gain=11.,mu=.79))
    # One nonlimiting frequency improves; worst sampled mu still worsens.
    value['candidates'][1]['result']['metrics'][5]['value']['value']=.95
    retain_decks(tmp_path,value)
    result=feedback.diagnose_campaign(value,artifact_root=tmp_path)
    codes={finding['code'] for finding in result['findings']}
    assert codes=={'NO_DESIGNED_OUTPUT_MATCH','CQ_DID_NOT_REPAIR_LIMITING_MU'}
    binding=result['candidate_diagnostics'][0]['fixture_binding']
    assert binding['cq_role']=='series_input_matching_capacitor'
    assert binding['designed_output_match_present'] is False
    assert binding['execution_authenticated'] is False
    assert any('27 C' in text and '25 C' in text for text in result['limitations'])


@pytest.mark.parametrize('tamper',['deck','escape','model','adapter','result_file','temperature'])
def test_source_facts_require_exact_compiler_and_binding(tmp_path,tamper):
    value=report(specimen())
    retain_decks(tmp_path,value)
    point=value['candidates'][0]
    if tamper=='deck':(tmp_path/'candidate_0000/amplifier/circuit.cir').write_text('altered',encoding='ascii')
    elif tamper=='escape':point['attempts'][0]['run_path']='../other'
    elif tamper=='model':point['result']['execution']['model_revision']='different'
    elif tamper=='adapter':point['result']['analysis_plan']['adapter_revision']='different'
    elif tamper=='result_file':
        point['result']['metrics'][0]['value']['value']=99.
    else:
        for metric in point['result']['metrics']:metric['conditions']['temperature_C']=25.
        yaml_io.write_yaml(tmp_path/point['attempts'][0]['result_path'],point['result'],overwrite=True)
    result=feedback.diagnose_campaign(value,artifact_root=tmp_path)
    assert result['candidate_diagnostics'][0]['fixture_binding']['status']=='unverified'
    assert not result['findings']


def test_snapshot_projects_old_report_without_rewriting_and_rejects_stored_tampering(tmp_path):
    value=report(specimen())
    retain_decks(tmp_path,value)
    path=tmp_path/'campaign.yaml'
    yaml_io.write_yaml(path,value)
    original=path.read_bytes()
    snapshot=campaign.snapshot(tmp_path)
    assert path.read_bytes()==original and 'amplifier_feedback' not in value
    assert snapshot['amplifier_feedback']['candidate_diagnostics'][0]['status']=='available'
    snapshot['amplifier_feedback']['candidate_diagnostics'][0]['constraints'][0]['deficit']=0.
    path.write_text(yaml_io.dumps(snapshot),encoding='utf-8')
    with pytest.raises(ValueError,match='Stored amplifier diagnostic'):
        campaign.snapshot(tmp_path)
