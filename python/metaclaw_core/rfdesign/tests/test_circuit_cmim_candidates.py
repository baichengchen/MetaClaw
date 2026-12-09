"""Portable numerical/mask consistency only; these fixtures are not RF results."""
from copy import deepcopy
import json
import math
import pytest
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign import circuit_diagnostic as c
from metaclaw_core.rfdesign.tests.test_circuit_diagnostic import supplied
from metaclaw_core.rfdesign.records import has_errors


def supplied_cmim():
    project,entry=supplied();baseline=entry['reports'][0]
    value={k:deepcopy(baseline[k]) for k in c.CMIM_KEYS if k in baseline}
    name='synthetic_cmim_candidate';cwd='synthetic/'+name
    value.update(id=name,source_schema=c.CMIM_SOURCE_SCHEMA,source_version=c.CMIM_SOURCE_VERSION,source_case='cmim_input_output',
        source_request_cwd=cwd+'/output_seed',case=name,cwd=cwd,source_leaves=deepcopy(baseline['topology']['leaves']),cmims=[],
        geometry_scope=c.CMIM_SCOPE,verification=deepcopy(c.VERIFICATION),matched_gain_requirement_db=20.,rf_qualified=False)
    receipt=value['execution_receipt'];receipt.update(case=name,cwd=cwd)
    ledger=receipt['ledger_receipt'];ledger.update(id=name,case=name);ledger['resources']['job_dir']=cwd
    receipt['stop_observation'].update(execution_id=name,case=name,job_dir=cwd)
    for identity,side,requested,nets in [('XS1_CQ',6.,50e-15,['RF_IN','S1_MATCH']),('XS2_C12',18.915,540e-15,['S2_COLLECTOR','RF_OUT'])]:
        size=round(side/.005);polygon={'outer_dbu':[[0,0],[size,0],[size,size],[0,size]],'holes_dbu':[]}
        geometry=dict(top_cell=identity,dbu_um=.005,layers=[dict(layer=layer,datatype=0,polygons=[deepcopy(polygon)]) for layer in (36,67,126,129)],
            labels=[dict(layer=63,datatype=0,text='SYNTHETIC masks only',position_dbu=[0,0],count=1)],
            terminals=[dict(name=name,gds_layer=layer,polygon_um=[[0.,0.],[side,0.],[side,side],[0.,side]],net=net)
                       for name,layer,net in zip(('PLUS','MINUS'),(126,67),nets)])
        part=dict(id=identity,requested_f=requested,pcell_estimate_f=requested,model_parameters={'w':side*1e-6,'l':side*1e-6},ownership=deepcopy(c.CMIM_OWNERSHIP),geometry=geometry)
        value['cmims'].append(part)
        leaf=next(l for l in value['source_leaves'] if l['id']==('CS2_C12' if identity=='XS2_C12' else identity))
        leaf.update(id=identity,ownership='actual_compact_model')
        if identity=='XS2_C12':leaf['source_leaf_id']='new_physical_output_cmim'
        leaf['source_tail']=['cap_cmim',*[f'{k}={v:.17g}' for k,v in part['model_parameters'].items()]]
        leaf['card']=' '.join([leaf['id'],*leaf['terminals'],*leaf['source_tail']])
    ri=lambda z:[z.real,z.imag]
    for sample in value['samples']:
        sample['output_loading']=[];cap=540e-15
        for drive in (0,1):
            current=-complex(*sample['current_into_dut_ri'][1][drive]);port=complex(*sample['voltage_ri'][1][drive])
            vc=current/(2j*math.pi*sample['frequency_hz']*cap);collector=port+vc+.055*current
            sample['output_loading'].append(dict(collector_voltage_ri=ri(collector),external_port_voltage_ri=ri(port),series_current_outward_ri=ri(current),
                intrinsic_cap_voltage_ri=ri(vc),series_impedance_ohm_ri=[.055,-1/(2*math.pi*sample['frequency_hz']*cap)],
                intrinsic_capacitance_from_native_f=cap,compact_series_loss_W=.5*.055*abs(current)**2,
                collector_branch_power_W=.5*(collector*current.conjugate()).real,external_branch_power_W=.5*(port*current.conjugate()).real,
                voltage_identity_absolute_error_V=abs(collector-port-vc-.055*current)))
    entry['cmim_candidates']=[value];return project,entry


def test_cmim_optional_record_roundtrips_without_changing_legacy_or_promoting_gain():
    project,entry=supplied_cmim();before=deepcopy(entry)
    bundle=rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})
    opened=rfdesign.reopen_bundle(json.dumps(bundle))
    assert not has_errors(opened['issues']) and opened['circuit_diagnostics'][entry['id']]==before
    assert opened['evaluations']==[] and not entry['rf_qualified']
    old=supplied(project)[1];stripped=deepcopy(entry);stripped.pop('cmim_candidates')
    assert stripped==old


@pytest.mark.parametrize('defect',['qualification','continuous','model_domain','execution','request_seed','requirement','gain','minimum','stability',
    'drive_missing','drive_swap','cap','loading_power','source_bias','old_fixture','mask_width','mask_hole','missing_cut','physical_pin','extra_field','path_type','leaf_type','boundary_type','numerical_type'])
def test_cmim_actual_bundle_boundary_rejects_independent_mutations(defect):
    project,entry=supplied_cmim();value=entry['cmim_candidates'][0];sample=value['samples'][0]
    if defect=='qualification':value['rf_qualified']=True
    elif defect=='continuous':value['continuous_band_verified']=True
    elif defect=='model_domain':value['model_validity']='qualified'
    elif defect=='execution':value['execution_receipt']['ledger_receipt']['id']=entry['reports'][0]['execution_receipt']['ledger_receipt']['id']
    elif defect=='request_seed':value['source_request_cwd']=value['cwd']
    elif defect=='requirement':value['matched_gain_requirement_db']=19.
    elif defect=='gain':sample['matched_transducer_gain_db']=21.
    elif defect=='minimum':value['sampled_minimum_matched_transducer_gain_db']=21.
    elif defect=='stability':sample['frequency_local_linear_stability']['mu']=42.
    elif defect=='drive_missing':sample['output_loading'].pop()
    elif defect=='drive_swap':sample['output_loading'].reverse()
    elif defect=='cap':sample['output_loading'][0]['intrinsic_capacitance_from_native_f']*=2
    elif defect=='loading_power':sample['output_loading'][0]['compact_series_loss_W']=1.
    elif defect=='source_bias':value['source_leaves'][0]['source_tail'][-1]='Nx=11'
    elif defect=='old_fixture':next(l for l in value['source_leaves'] if l['id']=='XS2_C12')['ownership']='unextracted_circuit_fixture'
    elif defect=='mask_width':value['cmims'][0]['geometry']['layers'][0]['polygons'][0]['outer_dbu'][1][0]+=1
    elif defect=='mask_hole':value['cmims'][0]['geometry']['layers'][0]['polygons'][0]['holes_dbu']=[[[1,1],[2,1],[2,2],[1,2]]]
    elif defect=='missing_cut':value['cmims'][0]['geometry']['layers'].pop()
    elif defect=='physical_pin':value['cmims'][0]['geometry']['terminals'][0]['net']='S2_COLLECTOR'
    elif defect=='path_type':value['cwd']=None
    elif defect=='leaf_type':value['source_leaves']=[None]
    elif defect=='boundary_type':value['boundary_dc_V']['rf_in']=False
    elif defect=='numerical_type':value['native_numerical_diagnostics']['warnings']={}
    else:value['target_pass']=True
    with pytest.raises(ValueError):rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})
