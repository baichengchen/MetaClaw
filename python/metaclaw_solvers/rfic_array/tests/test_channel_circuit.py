"""Software-only current PA source and wave tests; no native dispatch."""
from copy import deepcopy
from pathlib import Path
import shutil

import numpy as np
import pytest

from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import channel_circuit as cc

ROOT = Path(__file__).resolve().parents[4]
CAPSULE = ROOT/'research/artifacts/rfic-rigorous-continuation-03-20261002/channel-00'


@pytest.fixture
def prepared(tmp_path):
    if not CAPSULE.is_dir() or not cc.MODEL_ROOT.is_dir():
        pytest.skip('Retained local source/model bundle unavailable')
    # A file is sufficient to prepare; executing it is never part of these tests.
    exe = tmp_path/'never-executed-ngspice.exe'
    exe.write_bytes(b'Not an executable; source-only test')
    local = tmp_path/'capsule'
    shutil.copytree(CAPSULE,local)
    path = tmp_path/'diagnostic'
    cc.prepare(local,path,executable=exe)
    return path


def test_actual_current_process_cards_stay_byte_identical(prepared):
    assert (prepared/'source/pa_ch_00.sp').read_bytes() == (CAPSULE/'pa_ch_00.sp').read_bytes()
    text = (prepared/'source/pa_ch_00.sp').read_text()
    assert 'COLLECTOR BASE EMITTER SUBSTRATE npn13G2' in text
    assert 'MATCH BASE SUBSTRATE rhigh' in text
    assert text.count(' cap_cmim ') == 2
    deck = (prepared/'circuit.cir').read_text()
    assert '.temp 25\n' in deck and '.temp 27' not in deck
    assert '.lib models/cornerCAP.lib cap_typ' in deck
    assert '.lib models/cornerRES.lib res_typ' in deck
    assert 'pre_osdi models/r3_cmc.osdi' in deck
    assert 'XPA RF_IN RF_OUT VCC VBIAS 0 SUBSTRATE pa_ch_00' in deck
    assert deck.count('ac lin 1 60000000000 60000000000') == 2
    assert (prepared/'models/r3_cmc.osdi').is_file()
    request = cc.validate_prepared(prepared)
    assert request['frozen_requirement']['target']['value'] == 20
    assert request['frozen_requirement']['required_evidence'] == ['device_circuit','em_extracted']
    assert not request['extracted_channel_qualified']
    assert 'loaded_circuit_at_matching_reference_planes' in request['inherited_blockers']


@pytest.mark.parametrize('defect',['source','model','temperature','request','closure'])
def test_changed_input_or_scope_fails_closed(prepared,defect):
    if defect == 'source':
        path = prepared/'source/pa_ch_00.sp'
        path.write_text(path.read_text().replace('SUBSTRATE npn13G2','GND npn13G2'))
    elif defect == 'model':
        path = prepared/'models/resistors_mod.lib'
        path.write_text(path.read_text()+'\n* changed\n')
    elif defect == 'temperature':
        path = prepared/'circuit.cir'
        path.write_text(path.read_text().replace('.temp 25','.temp 27'))
    elif defect == 'closure':
        (prepared/'models/r3_cmc.osdi').unlink()
    else:
        request = yaml_io.read_yaml(prepared/'request.yaml')
        request['physical_qualified'] = True
        yaml_io.write_yaml(prepared/'request.yaml',request,overwrite=True)
    with pytest.raises((ValueError,FileNotFoundError)):
        cc.validate_prepared(prepared)


def _raw(path, values):
    """Independent tiny ASCII writer, only one observation per file."""
    lines = ['Title: independent software oracle','Plotname: AC Analysis','Flags: complex',
             f'No. Variables: {len(values)}','No. Points: 1','Variables:']
    lines += [f'\t{i}\t{name}\tvoltage' for i,name in enumerate(values)]
    lines += ['Values:']
    for i,value in enumerate(values.values()):
        z=complex(value)
        lines.append(('0\t' if i == 0 else '\t')+f'{z.real:.17g},{z.imag:.17g}')
    path.write_text('\n'.join(lines)+'\n')


def _outputs(prepared):
    (prepared/'native.log').write_text('No. of Data Rows : 1\n')
    dc = {'v(rf_in)':0.,'v(rf_out)':0.,'v(vcc)':1.4,'v(vbias)':1.1,
          'v(substrate)':.005,'v(xpa.collector)':1.4,'v(xpa.base)':.85,
          'v(xpa.emitter)':.01,'i(vcc)':-.01,'i(vbias)':-.0001}
    _raw(prepared/'op.raw',dc)
    # Independent oracle: reciprocal ideal through, S12=S21=1, S11=S22=0.
    # Two 50-ohm sources give each connected terminal V=.5 V and opposite I.
    for source in range(2):
        values = {'frequency':60e9,'v(rf_in)':.5,'v(rf_out)':.5,
                  'v(source_in)':int(source==0),'v(source_out)':int(source==1),
                  'i(vp0)':-.01 if source==0 else .01,
                  'i(vp1)':.01 if source==0 else -.01}
        _raw(prepared/f'ac_{source}.raw',values)


GOOD_EXECUTION = {'status':'completed','exit_code':0,'process_release_verified':True}


def test_independent_through_oracle_recovers_waves_without_physical_claim(prepared):
    _outputs(prepared)
    result = cc.parse(prepared,execution=GOOD_EXECUTION)
    matrix = np.asarray(result['S_ri'])
    assert np.allclose(matrix[0,:,:,0],[[0,1],[1,0]],atol=1e-14)
    assert np.allclose(matrix[0,:,:,1],0,atol=1e-14)
    assert abs(result['matched_transducer_gain_db']) < 1e-12
    assert result['dc_supplied_power_W'] == pytest.approx(.01411)
    assert result['device_voltage_observations']['vbe_V'] == pytest.approx(.84)
    assert result['physical_qualified'] is result['extracted_channel_qualified'] is False
    assert result['rf_requirement_evaluated'] is result['wp28_complete'] is False
    assert 'not_observed' in result['device_current_stress']


@pytest.mark.parametrize('defect',['unfinished','live_child','boolean_exit','missing_case','same_sources','wrong_current','wrong_frequency','native_failure'])
def test_incomplete_or_inconsistent_native_observations_rejected(prepared,defect):
    _outputs(prepared)
    receipt = deepcopy(GOOD_EXECUTION)
    if defect == 'unfinished':receipt['status']='timed_out'
    elif defect == 'live_child':receipt['process_release_verified']=False
    elif defect == 'boolean_exit':receipt['exit_code']=False
    elif defect == 'missing_case':(prepared/'ac_1.raw').unlink()
    elif defect == 'same_sources':shutil.copyfile(prepared/'ac_0.raw',prepared/'ac_1.raw')
    elif defect == 'native_failure':(prepared/'native.log').write_text('Error: no such device\n')
    else:
        path=prepared/'ac_0.raw'
        text=path.read_text()
        text=text.replace('60000000000,0','61000000000,0') if defect=='wrong_frequency' else text.replace('-0.01,0','0.01,0')
        path.write_text(text)
    with pytest.raises((ValueError,FileNotFoundError)):
        cc.parse(prepared,execution=receipt)


def test_prepare_never_overwrites_a_prior_run(prepared):
    with pytest.raises(FileExistsError):
        cc.prepare(CAPSULE,prepared,executable=yaml_io.read_yaml(prepared/'request.yaml')['command'][0])


def test_caller_cannot_choose_unfrozen_supplies():
    with pytest.raises(ValueError):cc.compile_deck({'VCC':1.5,'VBIAS':1.1})


def _campaign_receipt(prepared):
    request=yaml_io.read_yaml(prepared/'request.yaml')
    return {'schema':'metahz.rfic-engineering-worker/1','status':'PROCESS_COMPLETED',
        'command':request['command'],'cwd':str(prepared),'family':'channel_rf',
        'authority_ref':'received_campaign_authority','exit_code':0,
        'process_tree':{'scope':'windows_job_including_descendants',
            'active_processes':0,'total_processes':1,'terminated_by_limit':0,'root_exit_code':0},
        'memory':{'scope':'windows_job_committed_memory_including_descendants'},
        'ledger_receipt':{'test_only':True}}


def test_campaign_receipt_uses_observed_empty_tree_not_just_parent_exit(prepared):
    receipt=_campaign_receipt(prepared)
    yaml_io.write_yaml(prepared/'execution.yaml',receipt)
    execution=cc.campaign_execution(prepared)
    assert execution['process_release_verified'] is True
    assert execution['native_receipt']==receipt
    assert execution['release_evidence']['active_processes']==0


@pytest.mark.parametrize('defect',['live_child','missing_tree','wrong_scope','boolean_exit',
    'memory_limit','failed_close','different_command','different_directory','missing_ledger'])
def test_campaign_receipt_rejects_unproven_release_and_wrong_run(prepared,defect):
    receipt=_campaign_receipt(prepared)
    if defect=='live_child':receipt['process_tree']['active_processes']=1
    elif defect=='missing_tree':del receipt['process_tree']
    elif defect=='wrong_scope':receipt['process_tree']['scope']='root_process_only'
    elif defect=='boolean_exit':receipt['process_tree']['root_exit_code']=False
    elif defect=='memory_limit':receipt['process_tree']['terminated_by_limit']=1
    elif defect=='failed_close':receipt['status']='FAILED'
    elif defect=='different_command':receipt['command'][-1]='another.cir'
    elif defect=='different_directory':receipt['cwd']=str(prepared.parent)
    elif defect=='missing_ledger':del receipt['ledger_receipt']
    yaml_io.write_yaml(prepared/'execution.yaml',receipt)
    with pytest.raises(ValueError):cc.campaign_execution(prepared)


def _scoped_campaign_receipt(prepared):
    """Synthetic provenance fixture; never actual authority or native evidence."""
    receipt=_campaign_receipt(prepared)
    receipt['case']='synthetic_diagnostic'
    policy={'policy_id':'synthetic_completion','authority_ref':'synthetic_completion_authority',
        'deadline':{'mode':'unbounded'},'timeout_seconds':None,'requested_timeout_seconds':None}
    receipt['execution_policy']=deepcopy(policy)
    receipt['ledger_receipt']={'schema':'metahz.ado-native-execution/1','id':'synthetic_execution',
        'campaign_id':'synthetic_campaign','family':'channel_rf','case':receipt['case'],
        'status':'process_completed','worker_completion_status':'stopped','execution_policy':deepcopy(policy),
        'resources':{'job_dir':str(prepared),'command':deepcopy(receipt['command']),
            'operation':'component_dc_ac','subject':'rfic_component','authority_ref':receipt['authority_ref'],
            'scope_authority_ref':'synthetic_codesign_authority'}}
    return receipt


def test_diagnostic_authorization_is_separate_from_frozen_physical_blockers(prepared):
    _outputs(prepared);receipt=_scoped_campaign_receipt(prepared)
    yaml_io.write_yaml(prepared/'execution.yaml',receipt)
    request_before=(prepared/'request.yaml').read_bytes()
    result=cc.parse(prepared,execution=cc.campaign_execution(prepared))
    assert result['blockers']==yaml_io.read_yaml(prepared/'request.yaml')['inherited_blockers']
    assert 'applicable_physical_allocation' in result['blockers']
    assert result['blocker_scope']=='inherited_complete_channel_physical_requirements_not_schematic_dispatch'
    assert 'not a renewed time/count budget or a request for user approval' in result['physical_allocation_blocker_meaning']
    evidence=result['execution_authorization']
    assert evidence['status']=='RECORDED_DIAGNOSTIC_DISPATCH'
    assert evidence['operation']=='component_dc_ac' and evidence['subject']=='rfic_component'
    assert evidence['scope_authority_ref']=='synthetic_codesign_authority'
    assert evidence['execution_policy']['deadline']=={'mode':'unbounded'}
    assert evidence['future_dispatch_authorized'] is evidence['complete_channel_admission_established'] is False
    assert result['physical_qualified'] is result['rf_requirement_evaluated'] is False
    assert (prepared/'request.yaml').read_bytes()==request_before


@pytest.mark.parametrize('legacy',[False,True])
def test_no_authority_inferred_from_generic_or_incomplete_historical_receipt(prepared,legacy):
    _outputs(prepared);execution=deepcopy(GOOD_EXECUTION)
    if legacy:
        yaml_io.write_yaml(prepared/'execution.yaml',_campaign_receipt(prepared))
        execution=cc.campaign_execution(prepared)
    result=cc.parse(prepared,execution=execution)
    assert result['execution_authorization']['status']=='NOT_ESTABLISHED'
    assert result['execution_authorization']['future_dispatch_authorized'] is False
    assert 'applicable_physical_allocation' in result['blockers']


@pytest.mark.parametrize('defect',['job','command','operation','subject','family','case','authority',
    'unknown_worker','charge_policy','disabled_zero','boolean_limit','wrapper_mutation'])
def test_report_rejects_mismatched_recorded_dispatch(prepared,defect):
    _outputs(prepared);receipt=_scoped_campaign_receipt(prepared)
    charge=receipt['ledger_receipt'];resources=charge['resources']
    if defect=='job':resources['job_dir']=str(prepared.parent)
    elif defect=='command':resources['command'][-1]='unrelated.cir'
    elif defect=='operation':resources['operation']='full_array_rf'
    elif defect=='subject':resources['subject']='full_array'
    elif defect=='family':charge['family']='software'
    elif defect=='case':charge['case']='different_case'
    elif defect=='authority':resources['authority_ref']='different_authority'
    elif defect=='unknown_worker':charge['worker_completion_status']='unknown'
    elif defect=='charge_policy':charge['execution_policy']['policy_id']='different'
    elif defect=='disabled_zero':
        charge['execution_policy']['timeout_seconds']=0
        receipt['execution_policy']=deepcopy(charge['execution_policy'])
    elif defect=='boolean_limit':
        charge['execution_policy']['deadline']={'mode':'finite','seconds':True}
        charge['execution_policy']['timeout_seconds']=True
        receipt['execution_policy']=deepcopy(charge['execution_policy'])
    yaml_io.write_yaml(prepared/'execution.yaml',receipt)
    execution=cc.campaign_execution(prepared)
    if defect=='wrapper_mutation':execution['native_receipt']['case']='changed_wrapper'
    with pytest.raises(ValueError):cc.parse(prepared,execution=execution)
