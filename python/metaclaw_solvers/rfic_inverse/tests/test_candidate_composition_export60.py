"""End-to-end manufactured routing composition/export; no solver execution.

Only the completed-native-lineage boundary is substituted. Canonical routing
geometry, bias-only interfaces, raw DC replay, closed field loading, eighteen
native terminal equations, A/B/C composition and every export run normally.
The synthetic matrices/receipts are controls, never physical RF evidence.
"""
from copy import deepcopy
from pathlib import Path
import csv,json,shutil
import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse import candidate_composition60 as c
from metaclaw_solvers.rfic_inverse import routing60 as routing
from metaclaw_solvers.rfic_inverse import routing_interface60 as interface
from metaclaw_solvers.rfic_inverse import conditional_native_bias60 as dc
from metaclaw_solvers.rfic_inverse.design60 import compile_local_access_candidate60
from metaclaw_solvers.rfic_inverse.tests.test_conditional_coupling60 import manufactured
from metaclaw_solvers.rfic_inverse.tests.test_conditional_native_bias60 import control,write_raw
from metaclaw_solvers.rfic_inverse.tests.test_candidate_composition60 import records as field_records,save


@pytest.fixture
def source(tmp_path,manufactured,control,monkeypatch):
    pdk=Path(routing.PDK_ROOT).resolve();seen=[];original_rules=routing._rules
    def rules(root):
        assert Path(root).resolve()==pdk
        seen.append(str(root));return original_rules(root)
    monkeypatch.setattr(routing,'_rules',rules)
    parent=compile_local_access_candidate60(routing.PARAMETERS,candidate_id=routing.PARENT_ID)
    protocol=routing.frozen_protocol(created_at='2026-09-29T10:03:52.904+00:00',geometry_revision=routing.REVISION_V2)
    root=routing.compile_routing_candidate(parent,protocol,candidate_id='manufactured_export_root',pdk_root=pdk)
    root_descriptor=interface.compile_routing_interface(root,pdk_root=pdk)
    trial=routing.compile_bias_trial(root,parent,protocol,trial_id='manufactured_export_bias',base_supply_V=1.05,pdk_root=pdk)
    descriptor=interface.compile_routing_interface(trial,pdk_root=pdk)
    names=list(descriptor['unique_caps']);assert names==control[1]['contact_ids']
    reduction=dc.bind_reduction(trial,descriptor,names,control[1]['G_S'].copy(),
        control[1]['independent_joule_gram'].copy(),pdk_root=pdk)
    rawdir=tmp_path/'manufactured-dc';rawdir.mkdir()
    (rawdir/'circuit.cir').write_text(dc.compile_dc_deck(trial,reduction,pdk_root=pdk),encoding='ascii')
    write_raw(rawdir/'op.raw',control[2])
    point=dc.readback_native_point(trial,reduction,rawdir,pdk_root=pdk)
    assert point['metrics']['numerical_gates_passed'] and not point['native_evidence_verified']
    networks=deepcopy(manufactured[4])
    for block in networks:block['operating_point']=deepcopy(point['devices'][block['device_id']])
    ac=tmp_path/'manufactured-ac';ac.mkdir()
    lineage=dict(candidate_id=root['candidate_id'],trial_id=trial['candidate_id'],trial=trial,
        descriptor=descriptor,reduction=reduction,source_dc=point,networks=networks,DC_operation=str(rawdir))
    calls=[]
    def replay(path,**kwargs):
        assert Path(path)==ac and kwargs['expected_scene']==root and kwargs['expected_descriptor']==root_descriptor
        kwargs['checkpoint']();calls.append('manufactured_lineage_boundary');return lineage
    monkeypatch.setattr(c,'read_completed_lineage',replay)
    return dict(root=root,descriptor=root_descriptor,lineage=lineage,ac=ac,pdk=pdk,seen=seen,calls=calls,
        passive=deepcopy(manufactured[3]))


def closed_samples(directory,source,frequencies,*,current=True):
    numerical=[];currents=[]
    shared_base=directory/'common-base-assembly'
    for frequency in frequencies:
        path=directory/str(int(frequency/1e9));path.mkdir(parents=True)
        # Reuse the canonical closed-operation control factory, not an actual
        # solver artifact; replace its identities with this fresh source.
        record=field_records.__wrapped__(path)
        old_id=record['root_scene']['candidate_id'];old_member=record['root_descriptor']['member'];old_ac=str(record['ac_operation'])
        def rewrite(value,key=None):
            if isinstance(value,dict):return {k:rewrite(v,k) for k,v in value.items()}
            if isinstance(value,list):return [rewrite(v) for v in value]
            if key=='frequency_hz':return float(frequency)
            if value==old_id:return source['root']['candidate_id']
            if value==old_member:return source['descriptor']['member']
            if value==old_ac:return str(source['ac'])
            return value
        for file in path.rglob('*.json'):save(file,rewrite(json.loads(file.read_text())))
        save(path/'assembly/inputs/mesh/inputs/prepared-cad.json',dict(scene=source['root'],descriptor=source['descriptor'],pdk_root=str(source['pdk'])))
        if not shared_base.exists():
            shutil.copytree(path/'assembly',shared_base)
            original=json.loads((shared_base/'outputs/assembly-metadata.json').read_text())
            original['frequency_hz']=60e9
            for key in ('bound','candidate_summary'):original[key]['frequency_hz']=60e9
            save(shared_base/'outputs/assembly-metadata.json',original)
            declaration=json.loads((shared_base/'allocation.json').read_text());declaration['mesh_directory']=str(shared_base/'inputs/mesh')
            save(shared_base/'allocation.json',declaration)
        declaration=json.loads((path/'assembly/allocation.json').read_text())
        declaration.update(mode='frequency',assembly_operation=str(shared_base),mesh_directory=str(shared_base/'inputs/mesh'),frequency_hz=float(frequency))
        save(path/'assembly/allocation.json',declaration)
        end=json.loads((path/'assembly/completion.json').read_text());end.update(mode='frequency',status='frequency_completed_clean')
        save(path/'assembly/completion.json',end)
        metadata=json.loads((path/'assembly/outputs/assembly-metadata.json').read_text())
        metadata['candidate_summary'].update(nondispersive_reference_frequency_hz=60e9,exact_frequency_sample=True,
            interpolated=False,original_coefficients_reused_without_changes=True)
        save(path/'assembly/outputs/assembly-metadata.json',metadata)
        index=list(source['passive']['frequencies_hz']).index(frequency)
        passive=source['passive'];voltage=passive['voltage_basis_rms_V'][index];prescribed=passive['current_basis_into_rms_A'][index]
        np.savez(path/'numerical/outputs/conditional16port-original-SI-response.npz',voltage_all17=voltage,
            Z16=voltage[:,:16],current_all17=prescribed,frequency_hz=np.array([frequency]))
        native=path/'gpu';transfers=[dict(path=p.relative_to(native/'remote').as_posix(),bytes=p.stat().st_size)
            for p in (native/'remote').rglob('*') if p.is_file()]
        save(native/'download.json',dict(complete=True,transfers=transfers,download_bytes=sum(row['bytes'] for row in transfers)))
        numerical.extend(record['numerical_operations'])
        if current:currents.extend(record['current_operations'])
    return numerical,currents


@pytest.mark.parametrize('frequencies',[(60e9,),c.FREQUENCIES])
def test_complete_composition_and_exact_export_roundtrip(tmp_path,source,frequencies):
    numerical,current=closed_samples(tmp_path/'samples',source,list(reversed(frequencies)))
    result=c.compose_candidate(root_scene=source['root'],root_descriptor=source['descriptor'],ac_operation=source['ac'],
        numerical_operations=numerical,current_operations=current,checkpoint=lambda:None,memory_budget_bytes=2**30,pdk_root=source['pdk'])
    assert source['calls']==['manufactured_lineage_boundary'] and source['seen']
    assert result['pdk_root']==str(source['pdk']) and result['all_five_band_samples_present']==(len(frequencies)==5)
    assert not result['physical_qualification'] and not result['eligible'] and result['native_runs']==0
    assert list(result['bracket']['members'])==['A','B','C']
    assert result['bracket']['maximum_pairwise_absolute_S_difference'].shape==(len(frequencies),2,2)
    assert [r['frequency_hz'] for r in result['observations']]==list(frequencies)
    assert all(r['source_current_relative_error']==[.2]*17 for r in result['observations'])
    admissions=[];out=tmp_path/'exports'
    summary=c.retain_composition(result,out,checkpoint=lambda:None,admit=admissions.append)
    assert summary['exact_export_reread'] and summary['complete_original_terminal_count']==18 and admissions
    assert summary==json.loads((out/'composition-result.json').read_text())
    for member,item in result['bracket']['members'].items():
        assert item['S'].shape==(len(frequencies),2,2)
        assert not item['eligible'] and not item['qualification_passed']
        assert item['qualification_diagnostics']['source_current']['status']=='failed'
        assert not item['qualification_diagnostics']['source_current']['passed']
        with np.load(out/f'member-{member}-complex-arrays.npz',allow_pickle=False) as bank:
            expected=c.complex_export_arrays(item)
            assert set(bank.files)==set(expected)
            for key,value in expected.items():np.testing.assert_array_equal(bank[key],value)
            assert bank['S'].shape==(len(frequencies),2,2)
            total=0
            for device,row in item['native_terminal_observations'].items():
                n=len(row['terminal_order']);total+=n
                for kind in ('voltage_relative_rms_V','current_into_rms_A','original_current_into_rms_A'):
                    assert bank['native_'+device+'_'+kind].shape==(len(frequencies),n,2)
                    np.testing.assert_array_equal(bank['native_'+device+'_'+kind],row[kind])
                assert np.max(bank['native_'+device+'_relative_residual'])<1e-12
            assert total==18
            for block,row in item['composed']['interfaces'].items():
                for key,value in row.items():np.testing.assert_array_equal(bank['interface_'+block+'_'+key],value)
        text=(out/f'member-{member}.s2p').read_text()
        assert '# GHz S RI R 50' in text and 'qualification=false' in text
        data=np.array([[float(v) for v in line.split()] for line in text.splitlines() if line and line[0] not in '!#'])
        np.testing.assert_array_equal(data[:,0]*1e9,frequencies)
        for i,(a,b) in enumerate(((0,0),(1,0),(0,1),(1,1))):
            np.testing.assert_array_equal(data[:,1+2*i]+1j*data[:,2+2*i],item['S'][:,a,b])
        with (out/f'member-{member}-metrics.csv').open(newline='') as stream:csv_rows=list(csv.DictReader(stream))
        assert len(csv_rows)==len(frequencies)
        for actual,expected in zip(csv_rows,item['sampled_metrics']['frequencies']):
            assert float(actual['frequency_Hz'])==expected['frequency_Hz']
            assert float(actual['transducer_gain_dB'])==expected['transducer_gain_dB']
            assert float(actual['s11_dB'])==expected['s11_dB'] and float(actual['s22_dB'])==expected['s22_dB']
            assert actual['eligible']=='false' and actual['physical_qualification']=='false'
        sidecar=json.loads((out/f'member-{member}.json').read_text())
        assert sidecar['complete_original_terminal_count']==18 and not sidecar['eligible'] and not sidecar['physical_qualification']
        assert sidecar['qualification_diagnostics']['source_current']['status']=='failed'
        power=sidecar['qualification_diagnostics']['passive_power']
        assert power['passed'] and power['evidence_scope']==c.POWER_SCOPE
        assert not power['power_field_integral_crosscheck_verified'] and not power['qualifies_RF60_PASSIVE_POWER']
        assert sidecar['local_voltage_gauges']==item['composed']['local_voltage_gauges']
        assert len(sidecar['original_source_voltage_gauges'])==10
        assert 'cross-component' in sidecar['gauge_scope']
        assert not sidecar['power_field_integral_crosscheck_verified'] and not sidecar['qualifies_RF60_PASSIVE_POWER']
        assert sidecar['native_terminal_equation_max']<1e-12
    assert 'Field-integral power at a converged level' in summary['pending_qualification']
    assert summary['local_voltage_gauges']=={m:r['local_voltage_gauges'] for m,r in result['bracket']['members'].items()}
    assert not summary['power_field_integral_crosscheck_verified'] and not summary['qualifies_RF60_PASSIVE_POWER']
    with pytest.raises(FileExistsError):c.retain_composition(result,out,checkpoint=lambda:None,admit=lambda n:None)


def test_original_pdk_root_mismatch_refused_before_coupling(tmp_path,source):
    numerical,current=closed_samples(tmp_path/'samples',source,[60e9])
    with pytest.raises(ValueError,match='PDK root'):
        c.compose_candidate(root_scene=source['root'],root_descriptor=source['descriptor'],ac_operation=source['ac'],
            numerical_operations=numerical,current_operations=current,checkpoint=lambda:None,memory_budget_bytes=2**30,pdk_root=tmp_path/'foreign-pdk')
