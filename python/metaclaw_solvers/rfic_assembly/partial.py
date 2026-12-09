"""Reuse retained native components in an explicitly partial electronics study."""
from pathlib import Path
import time
import numpy as np
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.conventions import bits_from_word
from metaclaw_core.rfdesign.units import SPEED_OF_LIGHT_M_S
from metaclaw_solvers.rfic_distribution.network import solve_tree
from .network import import_component_network, cascade_states, reduce_electronics


def portable(value):
    if isinstance(value,np.ndarray):
        return portable(value.tolist())
    if isinstance(value,np.generic):
        return portable(value.item())
    if isinstance(value,complex):
        return {'re':float(value.real),'im':float(value.imag)}
    if isinstance(value,dict):
        return {str(k):portable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [portable(v) for v in value]
    return value


def native_partial(amplifier_path, phase_zero_path, phase_one_path, *, word=0, available_power_w=1e-6):
    started=time.perf_counter()
    paths=[Path(p) for p in (amplifier_path,phase_zero_path,phase_one_path)]
    records=[yaml_io.read_yaml(p,max_bytes=16*1024*1024) for p in paths]
    models=[import_component_network(r) for r in records]
    frequencies=models[0]['frequencies_hz']
    for i,model in enumerate(models):
        if not np.array_equal(model['frequencies_hz'],frequencies) or not np.array_equal(model['reference_ohm'],[50.,50.]):
            raise ValueError('Exact shared frequency/real-reference grid required; no interpolation here')
        if records[i].get('evidence',{}).get('domain')!='device_circuit':
            raise ValueError('Retained actual device-circuit results required')
    if records[0]['component_kind']!='amplifier' or [records[1].get('state'),records[2].get('state')]!=[0,1]:
        raise ValueError('An amplifier and ordered actual phase states0,1 are required')
    bits=bits_from_word(word)
    phase=np.repeat(np.stack([models[1]['S'],models[2]['S']])[None],16,axis=0)
    amp=np.repeat(models[0]['S'][None],16,axis=0)
    states=cascade_states(frequencies,phase,amp)
    # Explicit declared-line Wilkinson fixture, not geometry-derived extraction.
    epsilon_effective=4.
    beta=2*np.pi*frequencies*np.sqrt(epsilon_effective)/SPEED_OF_LIGHT_M_S
    arm_length=SPEED_OF_LIGHT_M_S/(4*60e9*np.sqrt(epsilon_effective))
    divider=solve_tree(frequencies,beta_per_m=beta,alpha_per_m=np.zeros(len(frequencies)),arm_length_m=arm_length)
    prepared=time.perf_counter()
    results=[]
    for fi,frequency in enumerate(frequencies):
        channels=np.stack([states[ch,bit,fi] for ch,bit in enumerate(bits)])
        reduction=reduce_electronics(divider['S'][fi],channels,available_power_w)
        drive=reduction['drive']
        x=reduction['electronics_response'][:,0]
        return_at_input=channels[:,0,0]*x[1:]
        distribution_a=np.concatenate(([x[0]],return_at_input))
        distribution_b=divider['S'][fi]@distribution_a
        results.append({'frequency_hz':float(frequency),'matched_test_load_incident_sqrt_w':drive,
                        'matched_test_load_power_w':abs(drive)**2,
                        'total_matched_test_load_power_w':float(np.vdot(drive,drive).real),
                        'source_net_input_power_w':float(abs(x[0])**2-abs(distribution_b[0])**2),
                        'effective_output_reflection':reduction['reflection'],
                        'reduction_condition':reduction['condition'],'reduction_residual':reduction['residual']})
    completed=time.perf_counter()
    return portable({'schema':'metahz.rfdesign-partial-electronics/v1','job_state':'succeeded',
            'study_id':'retained_native_components_with_declared_line_distribution',
            'physical_project_binding':None,'design_revision_id':None,
            'architecture_requested':'monolithic_on_die','active_channels':16,'word':word,'phase_bits':bits,
            'evidence_domain':'device_circuit','physical_qualified':False,
            'source_available_power_w':available_power_w,'results':results,
            'source_artifacts':[{'path':str(p.resolve()),'component_revision':r['design_revision_id'],
                                 'evidence':r['evidence']} for p,r in zip(paths,records)],
            'distribution':{'evidence_domain':'analytical','epsilon_effective':epsilon_effective,
                            'arm_length_m':arm_length,'reference_ohm':50.,'assumptions':divider['approximations']},
            'execution':{'native_launches':0,'preparation_seconds':prepared-started,
                         'reused_word_solve_seconds':completed-prepared,'total_seconds':completed-started,
                         'array_bytes':int(states.nbytes+divider['S'].nbytes)},
            'physical_radiation':{'job_state':'blocked','requirement_outcome':'not_evaluated',
                                  'reason_code':'FINITE_APERTURE_NETWORK_AND_VECTOR_FIELD_BASIS_MISSING'},
            'limitations':['Sixteen repeated native masters assume no inter-channel coupling outside the supplied divider.',
                           'Phase lines and PA matching/returns are circuit fixtures, not extracted physical geometry.',
                           'The retained component revisions do not bind to the educational project geometry.',
                           'Matched test loads are analysis terminations; these powers are not antenna feed results.',
                           'No antenna S, field basis, radiation, gain, nonlinear stability or fabrication claim.',
                           'Available drive is a small-signal scaling assumption, not a verified compression envelope.']})
