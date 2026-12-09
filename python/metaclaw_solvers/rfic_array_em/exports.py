"""Caller-owned complex embedded-field export and strict offline admission.

No Desktop construction, solve, license checkout or session attachment exists in
this module. The existing owned runner supplies fresh native context/sphere/power
readback callbacks; they are mandatory, not inferred from requested properties.
"""
from copy import deepcopy
import math
import numpy as np
from metaclaw_core.rfdesign.units import FREE_SPACE_IMPEDANCE_OHM
from metaclaw_solvers.rfic_assembly import validate_field_bundle
from metaclaw_solvers.rfic_assembly.network import complex_array
from metaclaw_solvers.rfic_inverse.coupling import finite_array


def _context(plan,record):
    for key,value in [('design_binding',plan['design_binding']),('simir_id',plan['simir_id']),
                      ('port_ids',plan['port_ids']),('frequency_hz',plan['frequency_hz']),
                      ('setup_sweep',plan['setup_sweep']),('phase_origin_m',plan['phase_origin_m'])]:
        if record.get(key)!=value: raise ValueError('Native context mismatch: '+key)
    if record.get('aedt_version')!='2024.2' or record.get('solution_type')!='Modal':
        raise ValueError('Pinned AEDT2024.2 Modal native context required')
    if record.get('native_port_references_ohm')!=[50.]*len(plan['port_ids']):
        raise ValueError('Native waves are not established real50ohm; explicit renormalization needed')
    for key in ('run_id','owned_session_id','saved_geometry_evidence_id','convergence_evidence_id','normalization_qualification_id'):
        if not isinstance(record.get(key),str) or not record[key]: raise ValueError('Missing native witness: '+key)
    if record.get('field_convention')!='peak_exp_positive_jwt_radius_phase_removed':
        raise ValueError('Native complex field convention not qualified')
    if record.get('native_field_origin')!='Global' or record.get('radiation_surface')!='all_assigned_radiation_surfaces':
        raise ValueError('Common global phase origin and complete radiation surface required')
    return deepcopy(record)


def prepare_native_rings(hfss,plan,*,readback_sphere):
    """Create Gaussian-latitude rings through documented PyAEDT1.0.1 API.

    One ring per nonuniform Gaussian theta avoids interpolating complex fields
    from a uniform angular grid. Native support/readback remains a live gate.
    """
    for ring in plan['rings']:
        setup=hfss.insert_infinite_sphere(definition='Theta-Phi',
            theta_start=ring['theta_deg'],theta_stop=ring['theta_deg'],theta_step=1,
            phi_start=ring['phi_start_deg'],phi_stop=ring['phi_stop_deg'],phi_step=ring['phi_step_deg'],
            units='deg',custom_radiation_faces=None,custom_coordinate_system=None,
            use_slant_polarization=False,name=ring['name'])
        if not setup or setup.name!=ring['name']: raise RuntimeError('Native ring creation failed or renamed')
        if readback_sphere(hfss,ring)!=ring: raise RuntimeError('Native ring readback differs from requested sampling')
    return {'ring_count':len(plan['rings']),'solve_performed':False}


def _ring_data(data,ring,frequency_hz,phi_count):
    if data is False or data is None: raise RuntimeError('Complex far-field report unavailable')
    if set(data.expressions)!= {'rETheta','rEPhi'}: raise ValueError('Both complex native polarizations required')
    if data.units_sweeps.get('Phi')!='deg' or data.units_sweeps.get('Theta')!='deg':
        raise ValueError('Native angular units must be explicit degrees')
    factor={'Hz':1.,'kHz':1e3,'MHz':1e6,'GHz':1e9}.get(data.units_sweeps.get('Freq'))
    if factor is None: raise ValueError('Unknown native frequency unit')
    theta=np.asarray(data.intrinsics.get('Theta'),float)
    frequency=np.asarray(data.intrinsics.get('Freq'),float)
    if theta.shape!=(1,) or not np.isclose(theta[0],ring['theta_deg'],rtol=0,atol=1e-8):
        raise ValueError('Native theta ring differs')
    if frequency.shape!=(1,) or not np.isclose(frequency[0]*factor,frequency_hz,rtol=1e-12,atol=0):
        raise ValueError('Native field frequency differs')
    expected=np.arange(phi_count)*ring['phi_step_deg']
    fields=np.empty((phi_count,2),complex)
    for j,expression in enumerate(('rETheta','rEPhi')):
        if data.units_data.get(expression)!='V': raise ValueError('Native radius-scaled field unit must be V')
        parts=[]
        for component in ('real','imag'):
            x,y=data.get_expression_data(expression,formula=component,convert_to_SI=False,sweeps='Phi')
            x=np.asarray(x,float);y=np.asarray(y,float)
            if x.shape!=(phi_count,) or y.shape!=(phi_count,) or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
                raise ValueError('Missing or nonfinite angular field samples')
            order=np.argsort(x)
            if not np.allclose(x[order],expected,rtol=0,atol=1e-8): raise ValueError('Native phi samples mismatch or duplicate endpoint')
            parts.append(y[order])
        fields[:,j]=parts[0]+1j*parts[1]
    return fields


def export_basis_column(hfss,simir,plan,*,source_id,readback_context,readback_sphere,
                        readback_powers,cancelled=None):
    """Export one already-solved unit incident source, checking state around IO.

    Existing source helper enforces zero power at every other source, native
    source/type/mode inventory, requested phase, and disabled post-processing.
    Caller owns exact session lifetime, budget, retained file writes and cleanup.
    """
    from simulation.adapters.hfss_construction.unit_sources import apply_unit_lumped_source,readback_unit_lumped_source
    if source_id not in plan['port_ids'] or simir!=plan['source_simir']:
        raise ValueError('Unknown source or source scene mismatch')
    before=_context(plan,readback_context(hfss))
    state=apply_unit_lumped_source(hfss,simir,source_id=source_id,native_port_names=plan['native_port_names'])
    rows=[]
    for ring in plan['rings']:
        if cancelled is not None and cancelled():
            return {'job_state':'cancelled','source_id':source_id,'complete':False,'completed_rings':len(rows),'basis_admitted':False}
        if readback_sphere(hfss,ring)!=ring: raise RuntimeError('Native sphere changed before export')
        data=hfss.post.get_solution_data(expressions=['rETheta','rEPhi'],setup_sweep_name=plan['setup_sweep'],
            domain='Sweep',variations={'Freq':[f"{plan['frequency_hz']:.17g}Hz"],'Theta':['All'],'Phi':['All']},
            primary_sweep_variable='Phi',report_category='Far Fields',context=ring['name'])
        rows.append(_ring_data(data,ring,plan['frequency_hz'],plan['grid']['quadrature']['phi_count']))
        readback_unit_lumped_source(hfss,simir,source_id=source_id,native_port_names=plan['native_port_names'])
    after=_context(plan,readback_context(hfss))
    if before!=after: raise ValueError('Native context changed during export')
    powers=readback_powers(hfss,source_id,plan['frequency_hz'])
    if powers.get('source_id')!=source_id or powers.get('frequency_hz')!=plan['frequency_hz']:
        raise ValueError('Native power evidence belongs to another source/frequency')
    record={'schema':'metahz.rfdesign-hfss-vector-column/v1','job_state':'succeeded','complete':True,
            'source_id':source_id,'frequency_hz':plan['frequency_hz'],'native_context':before,
            'native_source_readback':state,'peak_fields':np.concatenate(rows),
            'native_powers':powers,'grid':deepcopy(plan['grid']),'solve_performed':False,
            'physical_qualified':False}
    validate_column(plan,record)
    return record


def validate_column(plan,column):
    if column.get('schema')!='metahz.rfdesign-hfss-vector-column/v1' or column.get('job_state')!='succeeded' or column.get('complete') is not True:
        raise ValueError('Complete native field column required')
    if column.get('source_id') not in plan['port_ids'] or column.get('frequency_hz')!=plan['frequency_hz'] or column.get('grid')!=plan['grid']:
        raise ValueError('Column source/frequency/angular domain differs from plan')
    _context(plan,column['native_context'])
    source=column['native_source_readback']
    if source.get('source_id')!=column['source_id'] or source.get('native_source_tuple_verified') is not True or source.get('incident_power_w')!=1. or source.get('all_other_sources_zero') is not True:
        raise ValueError('One-watt independent source normalization not established')
    observed=source.get('native_readback',{}).get('sources',[])
    if len(observed)!=len(plan['port_ids']) or {r['source_id'] for r in observed}!=set(plan['port_ids']):
        raise ValueError('Incomplete native excitation state readback')
    for r in observed:
        if r.get('native_name')!=plan['native_port_names'][r['source_id']]:
            raise ValueError('Native source identity map differs from plan')
        if r.get('power_w')!=(1. if r['source_id']==column['source_id'] else 0.) or r.get('phase_deg')!=0. or r.get('mode')!=1:
            raise ValueError('Native excitation power/phase/mode differs from basis')
    if source.get('native_readback',{}).get('include_port_post_processing') is not False:
        raise ValueError('Unexpected port post-processing applied to native field waves')
    field=complex_array(column['peak_fields'])
    if field.shape!=(len(plan['grid']['weights_sr']),2): raise ValueError('Incomplete complex native vector field')
    power=column['native_powers']
    if power.get('source_id')!=column['source_id'] or power.get('frequency_hz')!=plan['frequency_hz']:
        raise ValueError('Native power identity mismatch')
    for key in ('incident_w','accepted_w','radiated_w'):
        if type(power.get(key)) not in (int,float) or not math.isfinite(power[key]): raise ValueError('Finite independent native powers required')
    tol=plan['power_relative_tolerance']
    if power['incident_w']!=1. or power['accepted_w']<0 or power['accepted_w']>1.+tol or power['radiated_w']<0 or power['radiated_w']>power['accepted_w']+tol:
        raise ValueError('Native passive power budget does not close')
    rms=field/math.sqrt(2)
    integrated=float(np.einsum('ac,ac,a->',rms.conj(),rms,plan['grid']['weights_sr']).real/FREE_SPACE_IMPEDANCE_OHM)
    # Relative to incident1W; separate small-radiation fractional convergence remains required.
    if abs(integrated-power['radiated_w'])>tol:
        raise ValueError('Peak/RMS field integral differs from independent native radiated power')
    return {'status':'pass','fields_rms':rms,'integrated_radiated_w':integrated,'native_radiated_w':power['radiated_w'],
            'power_error_w':abs(integrated-power['radiated_w']),'scientific_qualification':False}


def assemble_field_bundle(plan,columns,network,*,analysis_id,geometry_artifact_id,network_artifact_id,field_artifact_id):
    """Admit a complete ordered basis only against its exact passive network."""
    ports=plan['port_ids']
    if len(columns)!=len(ports) or {c['source_id'] for c in columns}!=set(ports): raise ValueError('Missing/duplicate embedded basis columns')
    for key,expected in [('port_ids',ports),('frequency_hz',plan['frequency_hz']),('design_binding',plan['design_binding']),
                         ('reference_impedance_ohm',[50.]*len(ports)),('reference_plane_ids',plan['reference_plane_ids'])]:
        if network.get(key)!=expected: raise ValueError('Network/basis mismatch: '+key)
    s=complex_array(network['s'])
    if s.shape!=(len(ports),len(ports)): raise ValueError('Full complex multiport matrix required')
    by_id={c['source_id']:c for c in columns};fields=[]
    for j,port in enumerate(ports):
        column=by_id[port];verified=validate_column(plan,column)
        if network.get('run_id')!=column['native_context']['run_id']: raise ValueError('Network/native field run differs')
        if network.get('native_context')!=column['native_context']:
            raise ValueError('Network/field native geometry, setup or normalization evidence differs')
        expected=1-float(np.vdot(s[:,j],s[:,j]).real)
        if abs(column['native_powers']['accepted_w']-expected)>plan['power_relative_tolerance']:
            raise ValueError('Native accepted power differs from complex network waves')
        fields.append(verified['fields_rms'])
    binding={**deepcopy(plan['design_binding']),'analysis_id':analysis_id,'geometry_artifact_id':geometry_artifact_id,
             'network_artifact_id':network_artifact_id,'field_artifact_id':field_artifact_id}
    bundle={**deepcopy(plan['grid']),'fields':np.asarray(fields),'network_s':s,
            'port_ids':ports[:],'network_port_ids':ports[:],'basis_excitation_port_ids':ports[:],
            'binding':binding,'network_binding':deepcopy(binding),'frequency_hz':plan['frequency_hz'],'network_frequency_hz':plan['frequency_hz'],
            'reference_impedance_ohm':[50.]*len(ports),'reference_plane_ids':plan['reference_plane_ids'],
            'phase_origin_m':plan['phase_origin_m'],'coordinate_frame':'right_handed_cartesian_xyz',
            'normalization':{'phasor':'exp_positive_jwt','outgoing':'exp_negative_jkr','amplitude':'rms',
                'field':'rE_exp_positive_jkr_per_incident_sqrt_w','unit':'V/sqrt(W)',
                'polarization_components':['theta','phi'],'wave_definition':'rms_real_reference_power'},
            'exterior':'homogeneous_lossless_free_space','evidence_domain':'em_extracted',
            'radiation_ownership':{'radiation_scope':'antenna_subsystem','driven_owner_ids':['aperture','upstream_circuit'],
                'included_owner_ids':['aperture'],'omitted_owner_ids':['upstream_circuit'],'complete_attachment_basis':False}}
    validate_field_bundle(bundle,s,tolerance=plan['power_relative_tolerance']/10)
    return bundle
