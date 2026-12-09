"""Canonical source -> explicit finite aperture SimIR; no solver launch."""
from copy import deepcopy
import math
import numpy as np
from metaclaw_solvers.rfic_assembly import prepare_aperture_case,gauss_sphere
from metaclaw_solvers.rfic_inverse.coupling import frequencies


def lower_aperture(project, *, created_at, channel_indices=tuple(range(16)),
                   frequency_hz=60e9, air_padding_wavelengths=.5):
    """Lower the literal generated on-die aperture with cuts at its owned planes.

    Non-selected channels are omitted only for a named reduced pilot. Full array
    always retains all16 radiators and its finite shared return/substrate. Active
    circuit geometry is not assigned to this passive EM partition.
    """
    source=prepare_aperture_case(project)
    if source['architecture']!='monolithic_on_die':
        raise ValueError('AiP transitions require a separate validated lowering; no on-die substitution')
    if not isinstance(created_at,str) or not created_at:
        raise ValueError('Explicit source timestamp required')
    frequency=float(frequencies([frequency_hz])[0])
    channels=list(channel_indices)
    if not channels or channels!=sorted(set(channels)) or any(type(i) is not int or not 0<=i<16 for i in channels):
        raise ValueError('Sorted unique canonical channel indices required')
    if not math.isfinite(air_padding_wavelengths) or not .25<=air_padding_wavelengths<=2:
        raise ValueError('Explicit bounded radiation-domain padding required')
    geometry=source['physical_geometry']
    by_id={s['id']:s for s in geometry['shapes']}
    keep=['shape.die.substrate','shape.die.ground','shape.die.ild']
    for i in channels:
        keep += [f'shape.ant_ch_{i:02d}.patch',f'shape.feed_ch_{i:02d}.trace_antenna_side',f'shape.feed_ch_{i:02d}.port_sheet']
    if any(k not in by_id for k in keep):
        raise ValueError('Generated component realization differs from reviewed aperture topology')
    # Deliberate native names do not replace authoritative shape IDs.
    names={s:f'obj_{j:03d}' for j,s in enumerate(keep)}
    frames=[{'id':'world','parent':None,'transform':{'translation':[0,0,0],'rotation':{'kind':'euler_xyz','value':[0,0,0]},'scale':[1,1,1]}}]
    nodes=[]
    for key in keep:
        shape=by_id[key];b=np.asarray(shape['bbox_m'],float)*1000;size=b[3:]-b[:3];center=(b[3:]+b[:3])/2
        frame='frame_'+names[key]
        frames.append({'id':frame,'parent':'world','transform':{'translation':center.tolist(),'rotation':{'kind':'euler_xyz','value':[0,0,0]},'scale':[1,1,1]}})
        if shape['kind']=='port_sheet':
            if size[1]!=0 or min(size[0],size[2])<=0: raise ValueError('Reviewed XZ feed sheet required')
            primitive={'kind':'plane','parameters':{'orientation':'ZX','size':[float(size[2]),float(size[0])]}}
            slots=[]
        else:
            if np.any(size<=0): raise ValueError('Nonzero finite physical solids required')
            primitive={'kind':'box','parameters':{'size':size.tolist()},'bounds':size.tolist()}
            slots=[{'slot':'body','material_id':shape['material_ref']}]
        nodes.append({'id':names[key],'kind':'object','label':key,'frame':frame,
                      'semantic_tags':['port_sheet'] if shape['kind']=='port_sheet' else [shape['kind']],
                      'geometry':primitive,'material_slots':slots})
    materials=[]
    for ident,m in geometry['stackup']['materials'].items():
        em={}
        for key,destination,unit in [('relative_permittivity','relative_permittivity',None),('loss_tangent','loss_tangent',None),('conductivity_s_per_m','conductivity','S/m')]:
            if key in m:
                em[destination]={'kind':'constant','value':m[key],'source_ref':'physical_stack'}
                if unit: em[destination]['unit']=unit
        if not em: raise ValueError('Unsupported material model without explicit EM quantities')
        materials.append({'id':ident,'name':ident,'aliases':[],'domains':{'em':em},'composition':[],
                          'provenance':[{'id':'physical_stack','kind':'assumption','label':m['provenance']}],'backend_names':{}})
    ports=[];bindings=[]
    for i in channels:
        p=source['antenna_boundaries'][i]
        path=np.asarray(p['integration_path']['points_m'],float)*1000
        if p['integration_path']['voltage_polarity']!='signal_positive_at_path_end': raise ValueError('Unknown voltage polarity')
        signal=by_id[f'shape.feed_ch_{i:02d}.trace_antenna_side']['bbox_m']
        if signal[1]!=p['reference_plane']['origin_m'][1]: raise ValueError('Feed cut differs from reference plane')
        # HFSS integrates E from signal to return; canonical path names positive end.
        ports.append({'id':p['id'],'kind':'lumped_port','frame':'world','target_node':names[p['geometric_surface_id']],
                      'frequency':{'value':frequency/1e9,'unit':'GHz'},'waveform':{
                          'integration_line':{'start':path[-1].tolist(),'end':path[0].tolist()},
                          'signal_node':names[f'shape.feed_ch_{i:02d}.trace_antenna_side'],
                          'reference_node':names['shape.die.ground'],
                          'impedance':{'value':50,'unit':'ohm'},'renormalize':False,'deembed':False}})
        bindings.append({'port_id':p['id'],'native_port_name':p['id'],'physical_port':deepcopy(p),
                         'native_integration_direction':'signal_to_return','canonical_path_reversed':True})
    simir={'schema':{'name':'metaclaw.simir','version':'0.1'},'metadata':{
        'id':project['design_id']+'_aperture_'+('_'.join(str(i) for i in channels)),
        'created_at':created_at,'intent':{'task_type':'antenna_design','summary':'Finite generated on-die passive aperture partition','audience':'engineer','metrics':['S','complex_embedded_fields']},
        'source_refs':[{'id':'physical_stack','kind':'assumption','label':source['technology_id']}],
        'verification':{'scope':'source_lowering_only','live_solver_executed':False}},
        'units':{'length':'mm','frequency':'GHz','time':'ns','temperature':'K','angle':'deg','coordinate_system':'right_handed_z_up'},
        'frames':frames,'materials':materials,'nodes':nodes,'relations':[],'excitations':ports,'sensors':[],
        'boundaries':[{'id':'open_domain','kind':'radiation','target':'domain','properties':{
            'all_sides':True,'padding':{'value':299792458./frequency*air_padding_wavelengths*1000,'unit':'mm'}}}],
        'studies':[{'id':'array_aperture','kind':'fem_frequency_domain','target_nodes':[n['id'] for n in nodes],
            'frequency':{'value':frequency/1e9,'unit':'GHz'},'mesh':{'resolution':'adaptive'},
            'solver_hints':{'execution_mode':'translate_only','evidence_policy':{
                'current_adapter_applies_setup_policy':True,
                'max_delta_s':.01,'minimum_passes':2,'minimum_converged_passes':2,'maximum_passes':8,'percent_refinement':20,'basis_order':1}},
            'outputs':[{'kind':'s_parameters','target':'finite_aperture_network','format':'touchstone'}]}],
        'adapter_policy':{'preferred_targets':['hfss'],'accuracy_mode':'engineering','require_loss_report':True,'allow_surrogates':False}}
    from simulation.simir.validate import validate_simir
    from simulation.adapters.hfss_adapter import HfssPyaedtAdapter
    errors=validate_simir(simir)
    assessment=HfssPyaedtAdapter().assess(simir)
    losses=[loss.to_dict() for loss in assessment.losses]
    from simulation.adapters.hfss_construction.backend import load_backend
    backend=load_backend()
    construction_errors=backend.source_boundary_lowering_errors(simir)
    from simulation.adapters.hfss_construction.setups import construction_policy_spec,excitation_context
    policy_context=excitation_context(simir,backend)
    setup_policies=[construction_policy_spec(study,backend,policy_context) for study in simir['studies']]
    construction_valid=not any(construction_errors.values()) and all(p.get('valid') is True for p in setup_policies)
    return {'schema':'metahz.rfdesign-hfss-aperture-source/v1','simir':simir,
        'design_binding':{k:source[k] for k in ('design_id','design_revision_id','architecture','technology_id')},
        'channel_indices':channels,'physical_shape_map':names,'port_bindings':bindings,
        'included_shape_ids':keep,'omitted_shape_ids':[s['id'] for s in geometry['shapes'] if s['id'] not in keep],
        'radiation_scope':'antenna_subsystem','reduced_pilot':len(channels)!=16,
        'schema_errors':errors,'adapter_compatible':assessment.compatible,'adapter_losses':losses,
        'construction_boundary_errors':construction_errors,
        'construction_setup_policies':setup_policies,
        'source_valid':not errors and assessment.compatible and construction_valid,'native_launches':0,'physical_qualified':False,
        'native_reference_gate':'All native unrenormalized port references must read back real50ohm; otherwise an explicit wave/basis transformation is required.',
        'limitations':['educational material stack, not native transistor PDK','upstream driven conductors omitted; antenna-subsystem scope only',
                       'mesh, contacts, native port impedance and field normalization need native qualification']}


def plan_basis_exports(source, *, frequency_hz, theta_count=16, phi_count=32, power_relative_tolerance=.02):
    if not source.get('source_valid'): raise ValueError('Valid canonical source required before export planning')
    f=frequencies(frequency_hz)
    if len(f)!=1 or f[0]!=source['simir']['studies'][0]['frequency']['value']*1e9:
        raise ValueError('Initial source supports its single explicitly solved adaptive frequency only')
    if not math.isfinite(power_relative_tolerance) or not 0<power_relative_tolerance<=.05: raise ValueError('Prospective power tolerance required')
    grid=gauss_sphere(theta_count,phi_count)
    ports=[p['port_id'] for p in source['port_bindings']]
    return {'schema':'metahz.rfdesign-hfss-vector-basis-plan/v1','design_binding':deepcopy(source['design_binding']),
            'source_simir':deepcopy(source['simir']),
            'simir_id':source['simir']['metadata']['id'],'port_ids':ports,
            'native_port_names':{p['port_id']:p['native_port_name'] for p in source['port_bindings']},
            'reference_plane_ids':[p['physical_port']['reference_plane_id'] for p in source['port_bindings']],
            'frequency_hz':float(f[0]),'setup_sweep':'array_aperture : LastAdaptive',
            'grid':{k:v.tolist() if isinstance(v,np.ndarray) else deepcopy(v) for k,v in grid.items()},
            'rings':[{'name':f'RFIC_GaussRing_{i:03d}','theta_deg':float(theta*180/np.pi),
                      'phi_start_deg':0.,'phi_stop_deg':360.-360./phi_count,'phi_step_deg':360./phi_count} for i,theta in enumerate(grid['theta_rad'][::phi_count])],
            'field_expressions':['rETheta','rEPhi'],'native_amplitude':'peak','canonical_amplitude':'rms',
            'conversion':'divide complex peak fields by sqrt(2); source is1W incident',
            'phase_origin_m':[0.,0.,0.],'radiation_scope':'antenna_subsystem',
            'power_relative_tolerance':power_relative_tolerance,'independent_excitations':len(ports),
            'field_storage_bytes':len(ports)*theta_count*phi_count*2*16,
            'expected_report_queries':len(ports)*theta_count,'native_launch_admitted':False}
