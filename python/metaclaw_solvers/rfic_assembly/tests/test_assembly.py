from copy import deepcopy
import math
import numpy as np
import pytest

from metaclaw_core.rfdesign.units import FREE_SPACE_IMPEDANCE_OHM
from metaclaw_core.rfdesign.waves import source_wave_from_available_power
from metaclaw_solvers.rfic_inverse.coupling import NetworkBlock,compose_networks
from metaclaw_solvers.rfic_assembly import (cascade_states,reduce_electronics,solve_loaded,
    gauss_sphere,validate_field_bundle,reconstruct,peak_metrics,search_words,fit_probe_calibration,
    validate_boundaries,ModelBeamEvaluator)


def electronics():
    d=np.zeros((17,17),complex)
    d[0,1:]=.2*np.exp(-1j*np.arange(16)*.01)
    d[1:,0]=d[0,1:]
    d[0,0]=.1j
    d[1:,1:]=.003*np.ones((16,16))
    channels=np.empty((16,2,2),complex)
    for i in range(16):
        channels[i]=[[.12j,.015*(i+1)/16],[1.7*np.exp(1j*i*.17),-.18+.1j]]
    antenna=.1*np.eye(16,dtype=complex)
    for i in range(0,16,2):
        antenna[i,i+1]=antenna[i+1,i]=.07j
    return d,channels,antenna


def bundle_fixture(s=None):
    grid=gauss_sphere(8,40)
    fields=np.zeros((16,len(grid['theta_rad']),2),complex)
    for i in range(16):
        fields[i,:,0]=np.sqrt(.4*FREE_SPACE_IMPEDANCE_OHM/(4*np.pi))*np.exp(1j*i*grid['phi_rad'])
    ports=[f'port_ant_ch_{i:02d}' for i in range(16)]
    binding={k:'fixture_'+k for k in ('design_id','design_revision_id','architecture','technology_id','analysis_id','geometry_artifact_id','network_artifact_id','field_artifact_id')}
    return dict(grid,fields=fields,port_ids=ports,network_port_ids=ports[:],basis_excitation_port_ids=ports[:],
        binding=binding,network_binding=binding.copy(),frequency_hz=60e9,network_frequency_hz=60e9,
        reference_impedance_ohm=[50]*16,reference_plane_ids=[p+'_plane' for p in ports],
        phase_origin_m=[0,0,0],coordinate_frame='right_handed_cartesian_xyz',
        network_s=np.zeros((16,16),complex) if s is None else s,
        normalization={'phasor':'exp_positive_jwt','outgoing':'exp_negative_jkr','amplitude':'rms',
                       'field':'rE_exp_positive_jkr_per_incident_sqrt_w','unit':'V/sqrt(W)',
                       'polarization_components':['theta','phi'],'wave_definition':'rms_real_reference_power'},
        exterior='homogeneous_lossless_free_space',evidence_domain='analytical',
        radiation_ownership={'radiation_scope':'antenna_subsystem','driven_owner_ids':['antenna','upstream'],
                             'included_owner_ids':['antenna'],'omitted_owner_ids':['upstream'],
                             'complete_attachment_basis':False})


def test_loaded_model_beam_evaluator_uses_actual_states_and_binding():
    d,c,s=electronics()
    bundle=bundle_fixture(s)
    states=np.repeat(c[:,None,None],2,axis=1)
    states[:,1,0,1,0]*=(-.47+.13j)
    identity={k:bundle['binding'][k] for k in ('design_id','design_revision_id','architecture','technology_id')}
    args=dict(model_identity=identity,frequency_hz=[60e9],distribution_s=d[None],channel_states=states,
              field_bundles=[bundle],target_sample_indices=[0],available_power_w=.001)
    evaluator=ModelBeamEvaluator(**args)
    zero,one=evaluator(0),evaluator(65535)
    assert zero['objective_w']!=pytest.approx(one['objective_w'])
    assert one['objective_w']/zero['objective_w']==pytest.approx(abs(-.47+.13j)**2,rel=.02)
    request=dict(model_identity=identity,objective='maximize_minimum_target_eirp',locked_bits={f'ch_{i:02d}':0 for i in range(1,16)},max_words=2,max_wall_s=5,batch_size=1)
    search=search_words(evaluator,request)
    assert search['exhaustive_for_declared_model']
    assert search['feasible_count']==0
    assert search['checkpoint']['summaries'][0]['objective_w']==zero['objective_w']
    bad=deepcopy(args);bad['field_bundles'][0]['network_frequency_hz']=59e9
    with pytest.raises(ValueError,match='frequency'): ModelBeamEvaluator(**bad)
    bad=deepcopy(args);bad['model_identity']['design_revision_id']='other'
    with pytest.raises(ValueError,match='identity'): ModelBeamEvaluator(**bad)
    bad=deepcopy(args);bad['field_bundles']=None
    with pytest.raises(ValueError,match='BASIS_MISSING'): ModelBeamEvaluator(**bad)


def test_no_launch_geometry_preparation_preserves_architecture_and_source():
    from metaclaw_core.rfdesign import create_project
    from metaclaw_solvers.rfic_assembly import prepare_aperture_case
    project=create_project()
    case=prepare_aperture_case(project)
    assert case['job_state']=='blocked'
    assert case['native_launches']==0
    assert len(case['antenna_boundaries'])==16
    assert case['architecture']=='monolithic_on_die'
    assert case['technology_id']=='dev_stack_monolithic_on_die'
    assert len(case['physical_geometry']['shapes'])==164
    assert case['minimum_generated_z_thickness_m']>0


def test_dense_reduction_equals_full_existing_mna_and_source_mismatch():
    d,c,s=electronics()
    gs=.2+.05j
    power=.001
    reduction=reduce_electronics(d,c,power,gs,.4)
    solved=solve_loaded(reduction,s)
    blocks=[NetworkBlock('distribution',[('in','0')]+[(f'ci{i}','0') for i in range(16)],'S',d[None])]
    blocks += [NetworkBlock(f'channel{i}',[(f'ci{i}','0'),(f'ao{i}','0')],'S',c[i][None]) for i in range(16)]
    blocks += [NetworkBlock('antenna',[(f'ao{i}','0') for i in range(16)],'S',s[None])]
    full=compose_networks([60e9],blocks,[],[('in','0')])
    e=source_wave_from_available_power(power,gs,.4)
    actual_input=e/(1-gs*full['S'][0,0,0])
    expected=full['interfaces']['antenna']['incident_sqrt_W'][0,:,0]*actual_input
    assert solved['incident_sqrt_w']==pytest.approx(expected,rel=1e-11,abs=1e-13)
    assert solved['source_incident_sqrt_w']==pytest.approx(actual_input)
    assert solved['residual']<1e-12
    assert np.max(abs(reduction['reflection']-np.diag(np.diag(reduction['reflection']))))>0
    assert not solved['stability_qualified']


def test_actual_state_matrices_cascade_not_ideal_signs():
    phase=np.zeros((16,2,1,2,2),complex)
    amplifier=np.zeros((16,1,2,2),complex)
    phase[:,0,0,1,0]=.8
    phase[:,1,0,1,0]=-.5+.1j
    amplifier[:,0,1,0]=2
    output=cascade_states([60e9],phase,amplifier)
    assert output[:,0,0,1,0]==pytest.approx(np.full(16,1.6))
    assert output[:,1,0,1,0]==pytest.approx(np.full(16,-1+.2j))


def test_feedback_fixture_and_nonpositive_individual_power_not_clipped():
    d,c,_=electronics()
    reduced=reduce_electronics(d,c,.001)
    reduced['reflection']=.2*np.eye(16)
    reduced['drive']=np.ones(16,dtype=complex)
    s=.1*np.eye(16)
    for i in range(0,16,2):
        s[i,i+1]=s[i+1,i]=.05
    result=solve_loaded(reduced,s)
    assert result['incident_sqrt_w']==pytest.approx(np.full(16,1/.97))
    reduced['reflection']=np.zeros((16,16))
    reduced['drive']=np.zeros(16,complex)
    reduced['drive'][0]=1
    result=solve_loaded(reduced,s)
    assert result['per_port_accepted_power_w'][1]<0
    assert result['active_reflection'][1] is None
    assert result['accepted_power_w']>0


def test_singular_or_nonpassive_array_rejected():
    d,c,s=electronics()
    reduction=reduce_electronics(d,c,.001)
    with pytest.raises(ValueError,match='generates'):
        solve_loaded(reduction,np.eye(16)*1.1)
    reduction['reflection']=np.eye(16)
    with pytest.raises(ValueError):
        solve_loaded(reduction,np.eye(16))


def test_full_sphere_rms_matrix_closure_and_vector_interference():
    bundle=bundle_fixture()
    validation=validate_field_bundle(bundle,bundle['network_s'])
    assert validation['radiation_matrix']==pytest.approx(.4*np.eye(16),abs=2e-15)
    assert sum(bundle['weights_sr'])==pytest.approx(4*np.pi)
    a=np.zeros(16,complex);a[0]=1;a[1]=1j
    result=reconstruct(bundle,a,np.zeros(16),.001)
    assert result['radiated_power_w']==pytest.approx(.8)
    assert result['radiation_efficiency']==pytest.approx(.4)
    direct=np.einsum('p,pac->ac',a,bundle['fields'])
    assert result['field_rms_radius_stripped_v']==pytest.approx(direct)
    assert np.ptp(result['intensity_w_per_sr'])>0  # coherent cross terms retained
    assert result['radiation_scope']=='antenna_subsystem'
    assert not result['complete_transmitter_claim']


@pytest.mark.parametrize('fault',['rms','power','order','scope','phi'])
def test_field_scope_normalization_and_axis_rejections(fault):
    bundle=bundle_fixture()
    if fault=='rms':bundle['normalization']['amplitude']='peak'
    if fault=='power':bundle['fields']*=2
    if fault=='order':bundle['network_port_ids']=list(reversed(bundle['network_port_ids']))
    if fault=='scope':bundle['radiation_ownership']['radiation_scope']='complete_assembly'
    if fault=='phi':bundle['phi_rad'][-1]=2*np.pi
    with pytest.raises(ValueError):
        validate_field_bundle(bundle,bundle['network_s'])


def test_finite_sector_mask_does_not_claim_local_sidelobe_or_hide_companion():
    b=bundle_fixture();a=np.ones(16,complex)
    result=reconstruct(b,a,np.zeros(16))
    peaks=peak_metrics(result,.6,0,.3)
    assert peaks['mirrored_sector_peak'] is not None
    assert peaks['global_peak'] is not None
    assert peaks['sidelobe_assessment']['outcome']=='inconclusive'
    with pytest.raises(ValueError):peak_metrics(result,.6,0,0)


def test_boundary_port_reference_and_ownership_checks():
    binding={'design_id':'d','design_revision_id':'r1','architecture':'monolithic_on_die','technology_id':'pdk'}
    boundaries=[{'id':i,'binding':binding,'signal_terminal_ids':[i+'.signal'],'return_terminal_ids':[i+'.return'],
                 'wave_definition':'rms_real_reference_power','phasor_convention':'exp(+j omega t), RMS, current into component',
                 'reference_impedance_ohm':50,'reference_plane_id':'sameplane','mode_id':'tem','positive_voltage_reference':'signal_return'} for i in ('a','b')]
    edges=[{'port_ids':['a','b']}]
    owners=[{'id':'model','region_ids':['route']}]
    assert validate_boundaries(boundaries,edges,owners,['route'],design_binding=binding)['status']=='pass'
    with pytest.raises(ValueError,match='DUPLICATE_PARASITIC_OWNER'):
        validate_boundaries(boundaries,edges,owners*2,['route'],design_binding=binding)
    boundaries[1]['reference_impedance_ohm']=75
    with pytest.raises(ValueError,match='PORT_REFERENCE_MISMATCH'):
        validate_boundaries(boundaries,edges,owners,['route'],design_binding=binding)


def test_search_cancellation_resume_locks_missing_constraints_and_model_identity():
    request={'model_identity':{'bundle':'fixture-v1'},'objective':'maximize_minimum_target_eirp',
             'locked_bits':{f'ch_{i:02d}':0 for i in range(3,16)},'max_words':8,'max_wall_s':10.,'batch_size':2}
    evaluations=[]
    def evaluator(word):
        evaluations.append(word)
        return {'model_identity':request['model_identity'],'objective_w':1-(word-5)**2/100,
                'validity':'valid','requirements':[{'id':'p','outcome':'pass'}]}
    first=search_words(evaluator,request,cancelled=lambda:len(evaluations)>=3)
    assert first['job_state']=='cancelled' and not first['exhaustive_for_declared_model']
    second=search_words(evaluator,request,first['checkpoint'])
    assert evaluations==list(range(8))
    assert second['selected']['word']==5
    assert second['exhaustive_for_declared_model']
    assert not second['complement_reduction_used']
    altered=deepcopy(request);altered['model_identity']['bundle']='fixture-v2'
    with pytest.raises(ValueError,match='identity'):
        search_words(evaluator,altered,first['checkpoint'])


def test_probe_calibration_identifies_only17_terms():
    words=[0]+[1<<i for i in range(16)]+[0xAAAA,0x5555]
    coefficients=np.arange(17)+1j*np.arange(17)[::-1]
    observations=[coefficients[0]+sum(coefficients[i+1]*((w>>i)&1) for i in range(16)) for w in words]
    fit=fit_probe_calibration(words,observations)
    assert fit['rank']==17
    assert fit['coefficients']==pytest.approx(coefficients)
    assert not fit['individual_states_identified']
    assert fit_probe_calibration([0,1],[0,1])['validity']=='invalid'
    with pytest.raises(ValueError):
        fit_probe_calibration(words,observations,model='individual32')
