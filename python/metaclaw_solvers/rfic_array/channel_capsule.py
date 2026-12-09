"""One physical channel's inspectable replay inputs, never a solver admission.

Consumes the existing canonical project, process projection and white-box
compiler. Unresolved loading, device access and extraction remain obligations;
neither a net name nor generated geometry supplies a qualified port or model.
"""
from copy import deepcopy
from pathlib import Path
import json

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import whitebox
from metaclaw_core.rfdesign.records import same
from . import technology, nonlinear, whitebox_sources

SCHEMA = 'metahz.rfic-channel-capsule/1'


def prepare_device_extraction(capsule_root, geometry_root, *, profile, component_id, destination):
    """Consume retained actual members for a separately admitted structural job.

    This never upgrades the capsule's passive-EM partition or RF readiness. A
    local master retains all missing parent-context obligations in the request.
    """
    from . import extraction_request
    return extraction_request.from_capsule(capsule_root, geometry_root,
        profile=profile, component_id=component_id, destination=destination)


def prepare(project, projection, *, pdk_source, channel_id='ch_00',recipe_variant='process_primitives'):
    """Build exact current component circuits and blocked extraction requests."""
    if channel_id not in [f'ch_{n:02d}' for n in range(16)]:
        raise ValueError('A canonical channel identity is required')
    selected=['pa_'+channel_id,'pc_'+channel_id]
    # This checks current source/technology and actual per-instance terminal IDs,
    # including authoritative old bindings; it does not trust friendly labels.
    whitebox._layout_index(project,projection)
    instances={i['component_id']:i for i in projection['instances']}
    if any(cid not in instances for cid in selected):
        raise ValueError('Both actual process instances are required')
    if recipe_variant=='process_common_substrate':
        from .physical_components import common_body_contract
        master=projection['masters'][instances['pc_'+channel_id]['master_id']]
        if master.get('body_contract')!=common_body_contract(pdk_source):
            raise ValueError('Common substrate recipe requires exact matching physical body intent')
    sources=whitebox_sources.build_sources(project,pdk_source=pdk_source,
        component_ids=selected,layout_projection=projection,recipe_variant=recipe_variant)
    whitebox_sources.validate_source_agreement(project,sources,pdk_source=pdk_source)
    compiled=whitebox.compile_whitebox(project,**sources,layout_projection=projection)
    cells={c['component_id']:c for c in compiled['components']}
    objects=[];included=[];excluded=[];unassigned=[]
    for cid in selected:
        instance=instances[cid];master=projection['masters'][instance['master_id']]
        seen=set()
        for shape in master['polygons']+master.get('mask_polygons_2d',[]):
            if shape['id'] in seen:raise ValueError('Duplicate physical object identity')
            seen.add(shape['id'])
            oid=cid+'::'+shape['id'];owner=shape.get('ownership')
            external=shape.get('external_em_included')
            if external is True and owner=='compact_model':
                raise ValueError('Compact-owned object cannot also be included in passive extraction')
            objects.append({'id':oid,'component_id':cid,'master_id':instance['master_id'],
                'source_object_id':shape['id'],'source_instance_id':shape.get('source_instance_id'),
                'representation':'mask_2d' if shape.get('z_min_m') is None else 'process_3d',
                'layer_id':shape['layer_id'],'declared_owner':owner,'external_em_included':external})
            if shape.get('z_min_m') is None and external is True:
                raise ValueError('Unresolved mask elevation cannot become passive 3D extraction geometry')
            if external is True and owner=='passive_em':included.append(oid)
            elif external is False and owner=='compact_model':excluded.append(oid)
            else:unassigned.append(oid)
    boundaries=[]
    for cid in selected:
        boundaries.extend(dict(deepcopy(b),component_id=cid)
                          for b in cells[cid]['extraction_partition']['device_boundaries'])
    ports=[dict(deepcopy(port),component_id=cid) for cid in selected for port in instances[cid].get('ports',[])]
    frequency=deepcopy(project['system_spec']['frequency'])
    domains=[nonlinear.model_domain(f) for f in frequency['initial_samples_hz']]
    other_models=[technology.model_domain_readiness(mid,fundamental_hz=f,
        harmonic_orders=list(range(1,nonlinear.HARMONICS+1)),corner=corner,temperature_c=27.)
        for f in frequency['initial_samples_hz']
        for mid,corner in [('rf_switch_device','mos_tt'),('passive_devices','cap_typ'),('passive_devices','res_typ')]]
    # A frequency/corner check is only one dimension. Do not assign an invented
    # range to power, load, substrate bias or combined passive corner sets.
    missing=['complete_parent_signal_return_routes','body_contact_and_extraction_mapping',
        'qualified_device_aware_extractor','physical_control_driver',
        'loaded_circuit_at_matching_reference_planes','qualified_passive_network',
        'intended_power_and_load_case_manifest','applicable_physical_allocation']
    extraction={'schema':'metahz.rfic-channel-extraction-request/1',
        'source_binding':deepcopy(compiled['binding']),'geometry_artifact_id':projection['artifact_id'],
        'scope':'Requested declared object partition; access boundary, substrate and shared coupling unqualified',
        'object_inventory':objects,'included_object_ids':included,'excluded_object_ids':excluded,
        'unassigned_object_ids':unassigned,'compact_boundaries':boundaries,
        'physical_ports':ports,'ordered_channel_wave_ports':None,
        'materials_and_stack':deepcopy(projection['process_stack']),
        'shared_substrate_return_partition':None,'boundary_conditions':None,
        'frequency_request':frequency,'harmonic_orders':list(range(1,nonlinear.HARMONICS+1)),
        'solver_dispatch_permitted':False,'status':'blocked',
        'missing':['admitted_compact_access_planes','shared_substrate_return_partition',
                   'ordered_channel_wave_ports','boundary_conditions','qualified_extractor_output']}
    state_records=cells['pc_'+channel_id]['state_biases']
    if {r['bit'] for r in state_records}!={0,1} or len(state_records)!=2:
        raise ValueError('Both exact source phase states required')
    requests=[]
    for state in sorted(state_records,key=lambda r:r['bit']):
        requests.append({'schema':'metahz.rfic-channel-state-request/1','bit':state['bit'],
            'source_binding':deepcopy(compiled['binding']),'channel_id':channel_id,
            'fixed_geometry_artifact_id':projection['artifact_id'],
            'component_circuit_files':[cid+'.sp' for cid in selected],
            'phase_biases':deepcopy(state['biases']),
            'amplifier_supplies':deepcopy(cells['pa_'+channel_id]['interface']['supplies']),
            'external_interfaces':{cid:deepcopy(cells[cid]['external_pins']) for cid in selected},
            'parent_connection_netlist':None,'source_load_boundary':None,
            'frozen_requirements':deepcopy(project['system_spec']['requirements']),
            'frequency_request':deepcopy(frequency),'power_load_case_manifest':None,
            'missing_members':list(missing),'phase_floor_policy':'Transmission floors must pass before evaluating phase separation',
            'rf_execution_eligible':False,'status':'blocked','physical_qualified':False})
    subset=deepcopy(projection)
    subset.pop('whitebox',None)
    # Keep the original projection and its full-population routing summary.
    # Cropping instances under the same artifact identity would misbind that
    # summary and discard the neighboring geometry relevant to shared coupling.
    subset['capsule_selected_instances']=selected
    subset['scope']='Unchanged retained geometry population, with explicit selected channel; no new physical qualification'
    return {'schema':SCHEMA,'channel_id':channel_id,'project':deepcopy(project),'source_binding':deepcopy(compiled['binding']),
        'selection':'Explicit canonical identity; default ch_00 is lowest stable identity, not claimed complete',
        'geometry_artifact_id':projection['artifact_id'],'geometry':subset,'whitebox':compiled,
        'state_requests':requests,'extraction_request':extraction,
        'model_validity':{'gain_model_cases':domains,'switch_passive_cases':other_models,
            'condition_origin':'Retained fixture model corners and27C, not qualification of the system nominal25C condition',
            'bias_geometry_inputs':{cid:deepcopy(cells[cid]['source_parameters']) for cid in selected},
            'power_load_domain':None,'coupled_bias_temperature_domain':None,
            'status':'not_established','physical_qualified':False},
        'readiness':{'source':'compiled_inspectable','layout':'retained_actual_geometry',
            'connectivity':'unqualified','extraction':'not_run','model_domain':'blocked',
            'rf_execution':'blocked','rf_performance':'not_evaluated','formal':'not_checked'},
        'missing_members':missing,'cost':{'new_native_launches':0,'future_loaded_campaign_seconds':None,
            'unknown_reason':'No qualified coupled channel adapter or representative loaded both-state execution'},
        'physical_qualified':False,'wp28_complete':False,'native_launches':0}


def write(capsule, destination):
    """Retain actual objects and circuits once; absent members have no fake files."""
    if (capsule.get('schema')!=SCHEMA or capsule.get('wp28_complete') is not False
            or capsule.get('physical_qualified') is not False or capsule.get('native_launches')!=0):
        raise ValueError('Unsupported capsule or qualification claim')
    channel=capsule.get('channel_id')
    if channel not in [f'ch_{n:02d}' for n in range(16)]:raise ValueError('Invalid capsule channel')
    ids=[c['component_id'] for c in capsule['whitebox']['components']]
    if sorted(ids)!=['pa_'+channel,'pc_'+channel]:raise ValueError('Unexpected capsule circuit identities')
    states=capsule['state_requests']
    if len(states)!=2 or any(type(s['bit']) is not int for s in states) or [s['bit'] for s in states]!=[0,1]:
        raise ValueError('Exact both-state requests required')
    if any(s['rf_execution_eligible'] is not False or s['physical_qualified'] is not False for s in states):
        raise ValueError('Prepared capsule cannot admit RF execution or qualification')
    if any(s['fixed_geometry_artifact_id']!=capsule['geometry_artifact_id'] for s in states):
        raise ValueError('Both states must use the same physical geometry')
    geometry=capsule['geometry'];compiled=capsule['whitebox'];extraction=capsule['extraction_request']
    binding=capsule['source_binding']
    if (any(not same(row.get('source_binding'),binding) for row in states+[extraction])
            or not same(compiled['binding'],binding)
            or any(s['channel_id']!=channel for s in states)
            or geometry['artifact_id']!=capsule['geometry_artifact_id']
            or extraction['geometry_artifact_id']!=geometry['artifact_id']
            or compiled['layout_artifact_id']!=geometry['artifact_id']):
        raise ValueError('Capsule source/channel/artifact bindings disagree')
    if (extraction['solver_dispatch_permitted'] is not False or extraction['status']!='blocked'
            or capsule['readiness']!={'source':'compiled_inspectable','layout':'retained_actual_geometry',
                'connectivity':'unqualified','extraction':'not_run','model_domain':'blocked',
                'rf_execution':'blocked','rf_performance':'not_evaluated','formal':'not_checked'}
            or capsule['model_validity']['physical_qualified'] is not False):
        raise ValueError('Prepared capsule cannot publish qualified/admitted status')
    whitebox.validate_whitebox(capsule['project'],compiled,layout_projection=geometry)
    root=Path(destination);root.mkdir(parents=True,exist_ok=False)
    for cell in capsule['whitebox']['components']:
        (root/(cell['component_id']+'.sp')).write_text(cell['circuit_text'],encoding='ascii')
    (root/'geometry.json').write_text(json.dumps(capsule['geometry'],separators=(',',':'),allow_nan=False),encoding='utf-8')
    for request in capsule['state_requests']:
        yaml_io.write_yaml(root/f"state-{request['bit']}.yaml",request)
    for name,key in [('whitebox.yaml','whitebox'),('extraction-request.yaml','extraction_request'),('model-validity.yaml','model_validity')]:
        yaml_io.write_yaml(root/name,capsule[key],max_bytes=16*1024**2)
    yaml_io.write_yaml(root/'project.yaml',capsule['project'],max_bytes=16*1024**2)
    manifest={k:deepcopy(v) for k,v in capsule.items() if k not in ('project','geometry','whitebox','state_requests','extraction_request','model_validity')}
    manifest['members']=sorted(p.name for p in root.iterdir())
    yaml_io.write_yaml(root/'capsule.yaml',manifest)
    return manifest
