"""Synthetic arithmetic/transport fixtures, never native RF evidence."""
from copy import deepcopy
import json
import math
import pytest
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign import circuit_diagnostic as c
from metaclaw_core.rfdesign.records import has_errors
from metaclaw_core.rfdesign.tests.test_circuit_cmim_candidates import supplied_cmim


def supplied_compact(cap=540e-15):
    project,entry=supplied_cmim();value=entry['cmim_candidates'][0]
    value['source_version']=c.CMIM_COMPACT_VERSION
    value['output_coupling_policy']=c.CMIM_COUPLING_POLICY
    # Independent synthetic phasors. This fixture asserts no PDK-model relation
    # between its geometric source dimensions and its chosen response value.
    ri=lambda z:[z.real,z.imag]
    for sample in value['samples']:
        for drive,row in enumerate(sample['output_loading']):
            current=-complex(*sample['current_into_dut_ri'][1][drive])
            port=complex(*sample['voltage_ri'][1][drive])
            vc=current/(2j*math.pi*sample['frequency_hz']*cap);collector=port+vc+.055*current
            row.update(collector_voltage_ri=ri(collector),intrinsic_cap_voltage_ri=ri(vc),
                series_impedance_ohm_ri=[.055,-1/(2*math.pi*sample['frequency_hz']*cap)],
                intrinsic_capacitance_from_native_f=cap,
                collector_branch_power_W=.5*(collector*current.conjugate()).real,
                voltage_identity_absolute_error_V=abs(collector-port-vc-.055*current))
    maximum=1/(2*math.pi*59e9*cap)
    value['native_output_loading_constraint']=dict(status='PASS' if maximum<=5 else 'NOT_MET',
        maximum_observed_reactance_ohm=maximum,maximum_allowed_reactance_ohm=5.,scope=c.CMIM_CONSTRAINT_SCOPE)
    return project,entry


@pytest.mark.parametrize('cap,status',[(540e-15,'PASS'),(530e-15,'NOT_MET')])
def test_compact_measured_outcomes_roundtrip_without_old_report_changes_or_adoption(cap,status):
    project,entry=supplied_compact(cap);original=deepcopy(entry)
    assert entry['cmim_candidates'][0]['native_output_loading_constraint']['status']==status
    bundle=rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})
    opened=rfdesign.reopen_bundle(json.dumps(bundle))
    assert not has_errors(opened['issues']) and opened['circuit_diagnostics'][entry['id']]==original
    assert entry['reports']==supplied_cmim()[1]['reports']
    assert opened['evaluations']==[] and not entry['rf_qualified'] and not entry['adopted']


@pytest.mark.parametrize('defect',['policy','policy_object','version','downgrade','constraint_missing','scope',
    'maximum','allowed','status','boolean_maximum','extra_field','missing_drive','late_drive_changed',
    'frequency','promotion','continuous','hidden_prediction'])
def test_compact_boundary_rejects_independent_constraint_and_sample_mutations(defect):
    project,entry=supplied_compact();value=entry['cmim_candidates'][0];constraint=value['native_output_loading_constraint']
    if defect=='policy':value['output_coupling_policy']='other-policy'
    elif defect=='policy_object':value['output_coupling_policy']={'version':c.CMIM_COUPLING_POLICY}
    elif defect=='version':value['source_version']='future-v3'
    elif defect=='downgrade':value['source_version']=c.CMIM_SOURCE_VERSION
    elif defect=='constraint_missing':value.pop('native_output_loading_constraint')
    elif defect=='scope':constraint['scope']='continuous-band verified'
    elif defect=='maximum':constraint['maximum_observed_reactance_ohm']=math.nextafter(constraint['maximum_observed_reactance_ohm'],math.inf)
    elif defect=='allowed':constraint['maximum_allowed_reactance_ohm']=5.001
    elif defect=='status':constraint['status']='NOT_MET'
    elif defect=='boolean_maximum':constraint['maximum_observed_reactance_ohm']=True
    elif defect=='extra_field':constraint['physical_qualified']=True
    elif defect=='missing_drive':value['samples'][-1]['output_loading'].pop()
    elif defect=='late_drive_changed':value['samples'][-1]['output_loading'][-1]['series_impedance_ohm_ri'][1]=-6.
    elif defect=='frequency':value['samples'][-1]['frequency_hz']=62e9
    elif defect=='promotion':value['rf_qualified']=True
    elif defect=='continuous':value['continuous_band_verified']=True
    else:constraint['status']='PREDICTED_PASS'
    with pytest.raises(ValueError):rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})


def test_not_met_cannot_be_relabelled_pass():
    project,entry=supplied_compact(530e-15)
    entry['cmim_candidates'][0]['native_output_loading_constraint']['status']='PASS'
    with pytest.raises(ValueError):rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})


def test_legacy_shape_still_rejects_new_constraint_fields():
    project,entry=supplied_cmim()
    entry['cmim_candidates'][0]['native_output_loading_constraint']={}
    with pytest.raises(ValueError):rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})


def test_explicit_v2_appends_to_v1_without_mutating_legacy_candidate_or_reports():
    project,entry=supplied_cmim();before=deepcopy(entry)
    value=supplied_compact()[1]['cmim_candidates'][0]
    name='synthetic_compact_v2';cwd='synthetic/'+name
    value.update(id=name,case=name,cwd=cwd,source_request_cwd=cwd+'/output_seed')
    receipt=value['execution_receipt'];receipt.update(case=name,cwd=cwd)
    receipt['ledger_receipt'].update(id=name,case=name)
    receipt['ledger_receipt']['resources']['job_dir']=cwd
    receipt['stop_observation'].update(execution_id=name,case=name,job_dir=cwd)
    entry['cmim_candidates'].append(value)
    bundle=rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})
    opened=rfdesign.reopen_bundle(json.dumps(bundle));assert not has_errors(opened['issues'])
    admitted=opened['circuit_diagnostics'][entry['id']]
    assert admitted['reports']==before['reports'] and admitted['cmim_candidates'][0]==before['cmim_candidates'][0]
    assert admitted['cmim_candidates'][1]==value
