"""Synthetic portable contract, no PDK/model/native execution or authenticity."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign import circuit_diagnostic as c
from metaclaw_core.rfdesign.process_geometry import source_input
from metaclaw_core.rfdesign.records import has_errors


def supplied(project=None):
    project=project or rfdesign.create_project()
    binding={k:project[k] for k in ('project_id','design_id','architecture')}
    binding['design_revision_id']=project['revision']['design_revision_id']
    req=next(r for r in project['system_spec']['requirements'] if r['id']=='req_amplifier_gain')
    reports=[]
    for case in c.CASES:
        # Explicit source cards are synthetic numeric fixtures, not PDK data.
        cards=[('Xnpn13G3','COLLECTOR BASE EMITTER SUBSTRATE','npn13G2 Nx=10'),
            ('XCQ','RF_IN MATCH','cap_cmim w=5e-6 l=5e-6'),('XR1','MATCH BASE SUBSTRATE','rhigh w=2e-6 l=7e-6 b=0 ps=1'),
            ('XC13','MATCH BASE','cap_cmim w=8e-6 l=8e-6'),('RRLQ','MATCH LIN','2.9'),('LLQ','LIN VBIAS','1e-10'),
            ('LL8','VCC COLLECTOR','1e-6'),('CC12','COLLECTOR RF_OUT','1e-6'),('RRE','EMITTER RETURN','0.2'),
            ('LLE','RETURN GND','2e-12'),('RRSUB','SUBSTRATE GND','10')]
        if case!='baseline':cards.append(('XR_FB','FB_MID BASE SUBSTRATE','rhigh w=2e-6 l=7e-6 b=0 ps=1'))
        if case=='feedback_1k':cards.append(('XC_FB','COLLECTOR FB_MID','cap_cmim w=8e-6 l=8e-6'))
        leaves=[]
        for stage in (1,2):
            for name,nodes,tail in cards:
                if (stage,name) in ((1,'CC12'),(2,'XCQ')):continue
                terminals=[{'RF_IN':'RF_IN' if stage==1 else 'S2_MATCH','RF_OUT':'RF_OUT','GND':'0'}.get(n,f'S{stage}_{n}') for n in nodes.split()]
                identity=name[0]+f'S{stage}_'+name[1:]
                leaves.append(dict(id=identity,stage=stage,source_leaf_id=name,terminals=terminals,source_tail=tail.split(),
                    ownership='actual_compact_model' if name.startswith('X') else 'unextracted_circuit_fixture',card=' '.join([identity,*terminals,tail])))
        leaves.append(dict(id='XC_INT',stage=None,source_leaf_id='XC13',terminals=['S1_COLLECTOR','S2_MATCH'],source_tail=['cap_cmim','w=8e-6','l=8e-6'],
            ownership='actual_compact_model',card='XC_INT S1_COLLECTOR S2_MATCH cap_cmim w=8e-6 l=8e-6'))
        command=['SYNTHETIC_NOT_EXECUTABLE','-n','-b','-o','native.log','circuit.cir'];cwd='synthetic/'+case
        tree=dict(scope='windows_job_including_descendants',active_processes=0,total_processes=2,root_exit_code=0,terminated_by_limit=0)
        ledger=dict(schema='metahz.ado-native-execution/1',id='synthetic_'+case,campaign_id='SYNTHETIC',family='channel_rf',case=case,
            engine=command[0],status='process_completed',worker_completion_status='stopped',
            resources=dict(job_dir=cwd,command=command,operation='component_dc_ac',subject='rfic_component'))
        stop=dict(schema='metahz.rfic-owned-process-stop/1',execution_id=ledger['id'],campaign_id='SYNTHETIC',family='channel_rf',case=case,
            job_dir=cwd,command=command,root_pid=123,root_exit_code=0,process_tree=deepcopy(tree),physical_qualified=False)
        report=dict(schema=c.REPORT_SCHEMA,version='source-derived-two-ce-five-samples-20261004-v1',case=case,
            topology=dict(version='source-derived-two-ce-20261004-v2',case=case,leaves=leaves,interstage=c.INTERSTAGE,
                omitted_source_occurrences=deepcopy(c.OMISSIONS),topology_change_reason=c.TOPOLOGY_REASON,physical_placement='unplaced_new_topology',
                parent_transform=None,source_geometry_reused_as_two_stage=False,adopted=False,physical_qualified=False),
            source_binding=deepcopy(binding),source_geometry_artifact_id='synthetic_'+case,frozen_requirement=deepcopy(req),
            temperature_c=25.,reference_ohm=[50.,50.],port_order=['RF_IN','RF_OUT'],matrix_axes=['frequency','outgoing_port','incident_port'],
            wave_definition='rms_real_reference_power',phasor='exp_positive_jwt',
            gain_definition='matched50ohm transducer gain=20log10(abs(S21)); not a canonical band verdict',
            command=command,cwd=cwd,outputs=['synthetic.raw'],physical_qualified=False,
            rf_requirement_evaluated=False,adopted=False,frequencies_hz=deepcopy(c.FREQUENCIES),
            operating_point_scope='one_shared_frozen_DC_bias_for_all_AC_samples',coverage='five_discrete_samples_not_continuous_band',
            continuous_band_verified=False,execution_receipt=dict(schema='metahz.rfic-engineering-worker/1',status='PROCESS_COMPLETED',
                command=command,cwd=cwd,exit_code=0,physical_qualified=False,pid=123,family='channel_rf',case=case,
                process_tree=tree,ledger_receipt=ledger,stop_observation=stop),
            stage_dc=[dict(stage=s,nodes=dict(vcc=1.4,vbias=1.1,collector=1.4,base=.9,emitter=0.,substrate=0.,i_vcc=-.01,i_vbias=0.),
                vbe_V=.9,vce_V=1.4,supplied_power_W=.014,intrinsic_current_stress_qualified=False) for s in (1,2)],
            boundary_dc_V=dict(rf_in=0.,rf_out=0.,s2_match=1.1),
            numerical_completion='finite_shared_op_and_ten_independent_single_frequency_ac_plots',
            native_numerical_diagnostics=dict(warnings=[],policy='SYNTHETIC only'),samples=[],
            sampled_minimum_matched_transducer_gain_db=20.,model_validity='unqualified; exact local source model closure is not a validity domain',
            limitations=['SYNTHETIC contract values, no actual native run'])
        for f in c.FREQUENCIES:
            report['samples'].append(dict(frequency_hz=f,S_ri=[[[.1,0],[.01,0]],[[10,0],[.1,0]]],
                voltage_ri=[[[.55,0],[.005,0]],[[5,0],[.55,0]]],current_into_dut_ri=[[[.009,0],[-.0001,0]],[[-.1,0],[.009,0]]],
                incident_condition=1.,power_identity_absolute_error_W=0.,matched_transducer_gain_db=20.,
                frequency_local_linear_stability=dict(k_factor=4.9405,delta_magnitude=.09,mu=.99/.209,mu_prime=.99/.209,
                    unconditionally_stable=True,stability_scope='SYNTHETIC frequency-local observation')))
        reports.append(report)
    entry=dict(schema=c.SCHEMA,id='synthetic_comparison',source_binding=dict(binding,component_id='pa_ch_00'),
        source_input=source_input(project),reports=reports,verification=deepcopy(c.VERIFICATION),
        physical_qualified=False,rf_qualified=False,adopted=False)
    return project,entry


def test_canonical_json_roundtrip_preserves_complete_reports_and_no_raw_lookup(monkeypatch):
    project,entry=supplied();before=deepcopy(entry)
    bundle=rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})
    def forbidden(*a,**k):raise AssertionError('No path/command consumption during import')
    monkeypatch.setattr(Path,'open',forbidden)
    reopened=rfdesign.reopen_bundle(json.dumps(bundle))
    assert not has_errors(reopened['issues']) and reopened['circuit_diagnostics'][entry['id']]==before
    assert reopened['evaluations']==[] and entry==before and c.current(entry,project)
    assert not reopened['verification']['solver_executed']
    assert 'circuit_diagnostics' not in rfdesign.export_bundle(project)


@pytest.mark.parametrize('mutate',[
    lambda e:e.update(schema='unknown'),lambda e:e.update(physical_qualified=True),lambda e:e.update(rf_qualified=True),
    lambda e:e.update(adopted=True),lambda e:e['verification'].update(execution_authenticated=True),
    lambda e:e['source_binding'].update(component_id='pc_ch_00'),lambda e:e['source_binding'].update(design_revision_id='rev_9999'),
    lambda e:e['source_input'].update(overrides={'wrong':{}}),lambda e:e['reports'].append(deepcopy(e['reports'][0])),
    lambda e:e['reports'][1].update(case='baseline'),lambda e:e['reports'][0].update(rf_requirement_evaluated=True),
    lambda e:e['reports'][0]['source_binding'].update(project_id='other'),
    lambda e:e['reports'][0]['frozen_requirement']['target'].update(value=10.),
    lambda e:e['reports'][0]['topology'].update(source_geometry_reused_as_two_stage=True),
    lambda e:e['reports'][0]['samples'][0]['S_ri'][0][0].__setitem__(0,float('nan')),
    lambda e:e['reports'][0]['samples'][0].update(matched_transducer_gain_db=25.),
    lambda e:e['reports'][0]['samples'][0]['frequency_local_linear_stability'].update(unconditionally_stable=False),
    lambda e:e['reports'][0].update(continuous_band_verified=True),lambda e:e['reports'][0].update(model_validity='qualified'),
    lambda e:e['reports'][0]['stage_dc'][0].update(intrinsic_current_stress_qualified=True),
    lambda e:e['reports'][0]['stage_dc'][0].update(supplied_power_W=1),
    lambda e:e['reports'][0]['execution_receipt'].update(exit_code=1),
])
def test_invalid_binding_values_and_qualification_never_enter_bundle(mutate):
    project,entry=supplied();mutate(entry)
    with pytest.raises(ValueError):rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})


def test_historical_retention_is_not_current_design_evidence():
    project,entry=supplied()
    edited=rfdesign.apply_transaction(project,dict(expected_revision_id='rev_0001',idempotency_key='footprint_edit',
        operations=[dict(op='set_parameter',scope='instance',entity_id='pa_ch_00',parameter='footprint_width',value=dict(value=.0004,unit='m'))]))
    assert edited['status']=='applied'
    bundle=rfdesign.export_bundle(edited['project'],circuit_diagnostics={entry['id']:entry})
    assert not c.current(entry,edited['project']) and not has_errors(rfdesign.reopen_bundle(bundle)['issues'])


def alter_leaf(entry,*,source='LLQ',all_stages=False):
    leaves=entry['reports'][0]['topology']['leaves']
    for leaf in leaves:
        if leaf['source_leaf_id']!=source:continue
        leaf['source_tail']=['2e-10'];leaf['card']=' '.join([leaf['id'],*leaf['terminals'],*leaf['source_tail']])
        if not all_stages:break


@pytest.mark.parametrize('name,mutate',[
    ('zero VI',lambda e:e['reports'][0]['samples'][0].update(voltage_ri=[[[0,0]]*2]*2,current_into_dut_ri=[[[0,0]]*2]*2)),
    ('voltage changed',lambda e:e['reports'][0]['samples'][0]['voltage_ri'][0][0].__setitem__(0,.6)),
    ('S wave contradiction with unchanged basis',lambda e:[e['reports'][0]['samples'][0]['voltage_ri'][0][0].__setitem__(0,.65),e['reports'][0]['samples'][0]['current_into_dut_ri'][0][0].__setitem__(0,.007)]),
    ('current sign',lambda e:e['reports'][0]['samples'][0]['current_into_dut_ri'][1][0].__setitem__(0,.1)),
    ('source swapped',lambda e:e['reports'][0]['samples'][0].update(voltage_ri=[[[.005,0],[.55,0]],[[.55,0],[5,0]]],current_into_dut_ri=[[[-.0001,0],[.009,0]],[[.009,0],[-.1,0]]])),
    ('condition changed',lambda e:e['reports'][0]['samples'][0].update(incident_condition=2)),
    ('residual changed',lambda e:e['reports'][0]['samples'][0].update(power_identity_absolute_error_W=1e-5)),
    ('degenerate basis',lambda e:e['reports'][0]['samples'][0].update(voltage_ri=[[[.55,0],[.55,0]],[[5,0],[5,0]]],current_into_dut_ri=[[[.009,0],[.009,0]],[[-.1,0],[-.1,0]]])),
    ('boolean tree',lambda e:e['reports'][0]['execution_receipt']['process_tree'].update(active_processes=False)),
    ('tree scope',lambda e:e['reports'][0]['execution_receipt']['process_tree'].update(scope='root_only')),
    ('ledger cwd',lambda e:e['reports'][0]['execution_receipt']['ledger_receipt']['resources'].update(job_dir='other')),
    ('ledger command',lambda e:e['reports'][0]['execution_receipt']['ledger_receipt']['resources'].update(command=['other'])),
    ('ledger family',lambda e:e['reports'][0]['execution_receipt']['ledger_receipt'].update(family='other')),
    ('ledger case',lambda e:e['reports'][0]['execution_receipt']['ledger_receipt'].update(case='other')),
    ('not stopped',lambda e:e['reports'][0]['execution_receipt']['ledger_receipt'].update(worker_completion_status='running')),
    ('wrong stop',lambda e:e['reports'][0]['execution_receipt']['stop_observation'].update(execution_id='other')),
    ('duplicate execution',lambda e:[e['reports'][1]['execution_receipt'][k].update(**{field:e['reports'][0]['execution_receipt']['ledger_receipt']['id']}) for k,field in [('ledger_receipt','id'),('stop_observation','execution_id')]]),
    ('duplicate geometry',lambda e:e['reports'][1].update(source_geometry_artifact_id=e['reports'][0]['source_geometry_artifact_id'])),
    ('only HBT',lambda e:e['reports'][0]['topology'].update(leaves=[l for l in e['reports'][0]['topology']['leaves'] if l['source_leaf_id']=='Xnpn13G3'])),
    ('missing interstage',lambda e:e['reports'][0]['topology']['leaves'].pop()),
    ('wrong terminal with coherent card',lambda e:[e['reports'][0]['topology']['leaves'][0]['terminals'].__setitem__(0,'WRONG'),e['reports'][0]['topology']['leaves'][0].update(card=' '.join([e['reports'][0]['topology']['leaves'][0]['id'],*e['reports'][0]['topology']['leaves'][0]['terminals'],*e['reports'][0]['topology']['leaves'][0]['source_tail']]))]),
    ('wrong ownership',lambda e:e['reports'][0]['topology']['leaves'][0].update(ownership='unextracted_circuit_fixture')),
    ('missing omission',lambda e:e['reports'][0]['topology'].update(omitted_source_occurrences=[])),
    ('stage value changed',lambda e:alter_leaf(e)),('shared case value changed',lambda e:alter_leaf(e,all_stages=True)),
])
def test_native_arithmetic_execution_and_exact_roster_mutations(name,mutate):
    project,entry=supplied();mutate(entry)
    with pytest.raises(ValueError):c.validate_entries({entry['id']:entry},project=project)
