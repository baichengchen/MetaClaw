"""Unchanged-source cascade and independent two-state wave oracles; no dispatch."""
from copy import deepcopy
from pathlib import Path
import shutil

import numpy as np
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import channel_loaded_diagnostic as loaded

ROOT=Path(__file__).resolve().parents[4]
CAPSULE=ROOT/'research/artifacts/rfic-rigorous-continuation-03-20261002/channel-00'


@pytest.fixture
def prepared(tmp_path):
    if not CAPSULE.is_dir() or loaded.pa.native_executable() is None:
        pytest.skip('Actual retained capsule and model installation unavailable')
    source=tmp_path/'source';shutil.copytree(CAPSULE,source)
    root=tmp_path/'pair';loaded.prepare(source,root)
    return root


def test_both_unchanged_circuits_and_off_devices_are_present(prepared):
    requests=loaded.validate_pair(prepared)
    assert [r['state'] for r in requests]==[0,1]
    for bit in (0,1):
        job=prepared/f'state-{bit}'
        for name in ('pa_ch_00.sp','pc_ch_00.sp'):
            assert (job/'source'/name).read_bytes()==(CAPSULE/name).read_bytes()
        phase=(job/'source/pc_ch_00.sp').read_text()
        assert phase.count(' sg13_lv_nmos ')==8 and phase.count(' rhigh ')==8
        assert phase.count('\nT')==2
        deck=(job/'circuit.cir').read_text()
        assert 'XPC RF_IN INTERSTAGE SEL SEL_N 0 SUBSTRATE pc_ch_00' in deck
        assert 'XPA INTERSTAGE RF_OUT VCC VBIAS 0 SUBSTRATE pa_ch_00' in deck
        assert '.lib models/cornerMOSlv.lib mos_tt' in deck
        assert 'pre_osdi models/psp103_nqs.osdi' in deck and '.temp 25' in deck
        assert 'additional' in loaded.ASSUMPTIONS['substrate']
        assert not requests[bit]['physical_qualified']
    assert requests[0]['phase_biases_V']=={'SEL':0.,'SEL_N':1.2}
    assert requests[1]['phase_biases_V']=={'SEL':1.2,'SEL_N':0.}


@pytest.mark.parametrize('defect',['source','model','state','geometry','substrate','requirements','remove_off'])
def test_pair_or_boundary_tamper_is_rejected(prepared,defect):
    job=prepared/'state-1'
    if defect in ('source','remove_off'):
        path=job/'source/pc_ch_00.sp';text=path.read_text()
        path.write_text(text.replace(' ng=8 ',' ng=2 ') if defect=='source' else '\n'.join(text.splitlines()[1:]))
    elif defect=='model':
        path=job/'models/sg13g2_moslv_mod.lib';path.write_text(path.read_text()+'\n* changed\n')
    else:
        request=yaml_io.read_yaml(job/'request.yaml')
        if defect=='state':request['state']=0
        elif defect=='geometry':request['geometry_artifact_id']='other'
        elif defect=='substrate':request['assumptions']['substrate']='grounded by default'
        else:request['frozen_requirements']=[]
        yaml_io.write_yaml(job/'request.yaml',request,overwrite=True)
    with pytest.raises(ValueError):loaded.validate_pair(prepared)


def _raw(path,values):
    lines=['Title: independent linear software oracle','Plotname: AC Analysis','Flags: complex',
        f'No. Variables: {len(values)}','No. Points: 1','Variables:']
    lines += [f'\t{i}\t{name}\tvoltage' for i,name in enumerate(values)]
    lines += ['Values:']
    for i,value in enumerate(values.values()):
        z=complex(value);lines.append(('0\t' if i==0 else '\t')+f'{z.real:.17g},{z.imag:.17g}')
    path.write_text('\n'.join(lines)+'\n')


def _outputs(root,transmissions=(1.,-1.)):
    for bit,h in enumerate(transmissions):
        job=root/f'state-{bit}';r=yaml_io.read_yaml(job/'request.yaml')
        (job/'native.log').write_text('No. of Data Rows : 1\n')
        dc={f'v({n})':0. for n in ('rf_in','interstage','rf_out','vcc','vbias','substrate','sel','sel_n','xpa.base','xpa.collector','xpa.emitter')}
        dc.update({'v(vcc)':1.4,'v(vbias)':1.1,'v(sel)':1.2*bit,'v(sel_n)':1.2*(1-bit),
            'v(xpa.base)':.85,'v(xpa.collector)':1.4,'i(vcc)':-.01,'i(vbias)':-.0001,'i(vsel)':0.,'i(vseln)':0.})
        rows=[line.split() for line in (job/'source/pc_ch_00.sp').read_text().splitlines()]
        for row in rows:
            if len(row)>5 and row[0].startswith('X') and row[5]=='sg13_lv_nmos':
                for node in row[1:5]:
                    if node not in ('RF_IN','RF_OUT','GND'):
                        dc['v(xpc.'+node.lower()+')']=0.
        for row in rows:
            if len(row)>4 and row[0].startswith('X') and row[4]=='rhigh':
                dc['v(xpc.'+row[2].lower()+')']=r['phase_biases_V'][row[1]]
        _raw(job/'op.raw',dc)
        # Analytic reciprocal matched network. Sources have Thevenin AC=1;
        # active terminal V=.5,I=.01; opposite V=h/2,I=-h/100.
        for excitation in (0,1):
            values={'frequency':60e9,'v(source_in)':int(excitation==0),'v(source_out)':int(excitation==1),
                'v(rf_in)':.5 if excitation==0 else h/2,
                'v(rf_out)':h/2 if excitation==0 else .5,'v(interstage)':.25,
                'i(vp0)':-.01 if excitation==0 else h/100,
                'i(vp1)':h/100 if excitation==0 else -.01}
            _raw(job/f'ac_{excitation}.raw',values)
        receipt={'schema':'metahz.rfic-engineering-worker/1','status':'PROCESS_COMPLETED','family':'channel_rf',
            'authority_ref':'received_campaign_authority','ledger_receipt':{'test_only':True},
            'cwd':str(job),'command':r['command'],'exit_code':0,
            'process_tree':{'scope':'windows_job_including_descendants','active_processes':0,'root_exit_code':0,'terminated_by_limit':0,'total_processes':1},
            'memory':{'scope':'windows_job_committed_memory_including_descendants'}}
        yaml_io.write_yaml(job/'execution.yaml',receipt)


def test_independent_opposite_phase_oracle_is_not_a_qualification(prepared):
    _outputs(prepared)
    result=loaded.parse_pair(prepared)
    assert abs(result['phase_error_from_pi_rad'])<1e-14
    assert abs(abs(result['phase_difference_rad'])-np.pi)<1e-14
    assert result['phase_status']=='FINITE_NONZERO_ARITHMETIC_ONLY'
    assert result['requirement_verdict']=='NOT_EVALUATED' and not result['phase_qualified']
    assert result['states'][0]['matched_transducer_gain_db']==pytest.approx(0.,abs=1e-12)
    assert len(result['states'][0]['phase_device_dc'])==8
    assert {r['VGS_V'] for r in result['states'][0]['phase_device_dc']}=={0.,1.2}
    assert not result['optimization_objective_eligible']


def test_zero_transmission_never_has_zero_phase_error(prepared):
    _outputs(prepared,transmissions=(1.,0.))
    result=loaded.parse_pair(prepared)
    assert result['phase_status']=='UNDEFINED_ZERO_TRANSMISSION'
    assert result['phase_difference_rad'] is result['phase_error_from_pi_rad'] is None


def test_partial_pair_cannot_report_phase(prepared):
    _outputs(prepared);(prepared/'state-1/ac_1.raw').unlink()
    with pytest.raises(FileNotFoundError):loaded.parse_pair(prepared)


def test_duplicate_state_bias_observations_fail_even_with_valid_files(prepared):
    _outputs(prepared)
    shutil.copyfile(prepared/'state-0/op.raw',prepared/'state-1/op.raw')
    with pytest.raises(ValueError,match='bias'):loaded.parse_pair(prepared)


@pytest.fixture
def common_body_prepared(tmp_path):
    import json
    from metaclaw_solvers.rfic_array import channel_capsule,physical_components
    if not CAPSULE.is_dir() or loaded.pa.native_executable() is None:
        pytest.skip('Actual retained capsule and model installation unavailable')
    project=yaml_io.read_yaml(CAPSULE/'project.yaml')
    projection=json.loads((CAPSULE/'geometry.json').read_text())
    projection['artifact_id']='test_common_substrate_intent'
    pdk=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
    phase=next(i for i in projection['instances'] if i['component_id']=='pc_ch_00')
    projection['masters'][phase['master_id']]['body_contract']=physical_components.common_body_contract(pdk)
    for terminal in phase['terminals']:
        if terminal['id'].endswith('.TIE'):terminal['circuit_binding']['net']='SUBSTRATE'
    source=tmp_path/'common_capsule'
    capsule=channel_capsule.prepare(project,projection,pdk_source=pdk,recipe_variant='process_common_substrate')
    channel_capsule.write(capsule,source)
    pair=tmp_path/'common_pair'
    loaded.prepare(source,pair,body_variant=loaded.BODY_VARIANT)
    return pair


def test_explicit_common_body_preserves_finite_return_and_two_states(common_body_prepared):
    requests=loaded.validate_pair(common_body_prepared)
    assert all(r['body_variant']==loaded.BODY_VARIANT for r in requests)
    assert all(r['proposed_limits']['seconds'] is None for r in requests)
    text=(common_body_prepared/'state-0/source/pa_ch_00.sp').read_text()
    assert 'RRSUB SUBSTRATE GND 10' in text
    phase=(common_body_prepared/'state-0/source/pc_ch_00.sp').read_text()
    assert phase.count('SUBSTRATE sg13_lv_nmos')==8
    _outputs(common_body_prepared)
    result=loaded.parse_pair(common_body_prepared)
    assert all(s['body_variant']==loaded.BODY_VARIANT for s in result['states'])
    assert all('finite-return' in d['body_reference'] for s in result['states'] for d in s['phase_device_dc'])
    assert result['physical_qualified'] is False


def test_common_body_is_not_accepted_as_historical_grounded_bulk(common_body_prepared):
    with pytest.raises(ValueError,match='eight-MOS'):
        loaded._source(common_body_prepared/'state-0/source')
    job=common_body_prepared/'state-1'
    request=yaml_io.read_yaml(job/'request.yaml');request.pop('body_variant')
    yaml_io.write_yaml(job/'request.yaml',request,overwrite=True)
    with pytest.raises(ValueError):loaded.validate_pair(common_body_prepared)


def test_new_body_variant_never_adds_an_ideal_body_short():
    before=loaded.compile_deck(0)
    after=loaded.compile_deck(0,loaded.BODY_VARIANT)
    assert before.splitlines()[1:]==after.splitlines()[1:]
    with pytest.raises(ValueError):loaded.compile_deck(0,'ground_by_name')
