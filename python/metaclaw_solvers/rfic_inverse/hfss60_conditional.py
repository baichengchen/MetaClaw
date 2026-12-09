"""No-launch HFSS lowering of the exact conditional full-S1 Maxwell member.

This uses the established HFSS lowerer's geometry, materials and signed port
conversion. It adds the original finite floating PEC contacts and records the
conditional ownership explicitly. No simulator, native admission, calibrated
device boundary or physical qualification is provided by this module.
"""
from __future__ import annotations

from copy import deepcopy
from decimal import Decimal
import json
from pathlib import Path
import numpy as np

from . import hfss60
from . import hfss60_mesh_policy
from .conditional_interface60 import _box, _overlap, _subtract, _volume
from .conditional_material_contacts60 import compile_contact_contract
from .coupling60 import conditional_binding
from .fem_apf60 import S1_SOURCE_IDS

SCHEMA = 'metaclaw.rfic60-hfss-conditional-request/1'
PURPOSE = 'conditional_diagnostic'
MAX_FRAGMENTS = 4096
ROUTING_PARTITION_PROFILE = 'routing_v2_exact_partition_8192_v1'
ROUTING_MAX_FRAGMENTS = 8192


def _share_identical_material_definitions(simir):
    """Intern identical material physics; every body keeps its exact assignment.

    Partition pieces are separate volumes but do not need duplicate definitions.
    All nonidentity fields, including source provenance, must agree exactly.
    """
    unique, by_physics, mapping = [], {}, {}
    for material in simir['materials']:
        physics = {key:value for key,value in material.items() if key not in ('id','name','aliases')}
        key = json.dumps(physics,sort_keys=True,separators=(',',':'),allow_nan=False)
        if key not in by_physics:
            by_physics[key] = material['id']
            unique.append(material)
        mapping[material['id']] = by_physics[key]
    if len(mapping) != len(simir['materials']):
        raise ValueError('Duplicate original material identity')
    for node in simir['nodes']:
        for slot in node.get('material_slots',[]):
            slot['material_id'] = mapping[slot['material_id']]
    simir['materials'] = unique
    return dict(schema='metaclaw.rfic60-conditional-material-sharing/1',
        original_definition_count=len(mapping),shared_definition_count=len(unique),
        original_material_id_to_shared_id=mapping,
        exact_nonidentity_definition_fields_preserved=True,geometry_or_material_coefficients_changed=False)


def _body(original, identifier, bounds):
    result = deepcopy(original)
    result.update(object_id=identifier,
        outer_um=[[bounds[0], bounds[1]], [bounds[3], bounds[1]],
                  [bounds[3], bounds[4]], [bounds[0], bounds[4]]], holes_um=[],
        z_min_um=bounds[2], thickness_um=bounds[5]-bounds[2],
        lateral_bounds_um=[bounds[0], bounds[1], bounds[3], bounds[4]],
        relative_permeability=original.get('relative_permeability', 1.),
        loss_tangent=original.get('loss_tangent', 0.))
    return result


def _conditional_geometry(scene, descriptor, contract, checkpoint, *, maximum_fragments=MAX_FRAGMENTS):
    """Exact material unions and conductor-over-background priority, once.

    Background fragments already exclude the three numerical electrodes. Other
    finite conductors replace their intersecting background exactly as the
    retained OCC material assignment does. No compact-interior vacuum is added.
    """
    if maximum_fragments not in (MAX_FRAGMENTS, ROUTING_MAX_FRAGMENTS):
        raise ValueError('Closed conditional partition ceiling required')
    originals = {p['id']: p['original'] for p in contract['primitive_provenance']}
    primitive_to_bodies, conductors, provenance = {}, [], []
    for group in contract['conductor_unions']:
        if checkpoint:
            checkpoint()
        names = []
        for index, bounds in enumerate(group['disjoint_boxes_um']):
            identity = group['id']+'/part:'+str(index)
            names.append(identity)
            conductors.append(_body(originals[group['primitive_ids'][0]], identity, bounds))
            provenance.append(dict(object_id=identity, role='conductor', bounds_um=deepcopy(bounds),
                conductor_union=group['id'], original_primitive_ids=deepcopy(group['primitive_ids'])))
        for primitive in group['primitive_ids']:
            primitive_to_bodies[primitive] = names
    cuts = [_box(body) for body in conductors]
    backgrounds, accounting = [], []
    for source in descriptor['background_fragments']:
        if checkpoint:
            checkpoint()
        original = _box(source)
        pieces = [original]
        for cut in cuts:
            if not _overlap(original, cut):
                continue
            pieces = [part for piece in pieces for part in _subtract(piece, cut)]
            if len(pieces)+len(backgrounds)+len(conductors) > maximum_fragments:
                raise MemoryError('Conditional HFSS exact material-fragment ceiling exceeded')
        remaining = sum((_volume(b) for b in pieces), Decimal(0))
        if not 0 <= remaining <= _volume(original):
            raise ValueError('Background replacement volume accounting differs')
        accounting.append(dict(original_object_id=source['object_id'],
            original_volume_um3=str(_volume(original)), remaining_volume_um3=str(remaining),
            conductor_replacement_um3=str(_volume(original)-remaining)))
        for index, bounds in enumerate(pieces):
            identity = source['object_id']+'/hfss-part:'+str(index)
            backgrounds.append(_body(source, identity, bounds))
            provenance.append(dict(object_id=identity, role='background', bounds_um=deepcopy(bounds),
                original_background_id=source['object_id']))
    # Each union was independently proven by compile_contact_contract; this
    # checks the final finite-material domains including every background cut.
    boxes = cuts+[_box(body) for body in backgrounds]
    for index, a in enumerate(boxes):
        if checkpoint and index % 32 == 0:
            checkpoint()
        if any(_overlap(a, b) for b in boxes[:index]):
            raise ValueError('Conditional HFSS finite-material volumes overlap')
    resolved = deepcopy(scene)
    resolved['numerical_geometry'] = dict(units='um', conductors=conductors, background_volumes=backgrounds)
    resolved['ports'] = deepcopy(descriptor['ports'])
    # SimIR's generic parameter walker treats historical proposal dictionaries
    # containing ``parameter_id`` as executable parameter expressions. Preserve
    # that history outside SimIR in the exact request binding; the derived
    # scene states where it lives without changing any geometry or parameters.
    resolved['lineage'] = dict(source='exact_conditional_material_partition',
        original_lineage_location='request.binding.conditional_interface.source_scene.lineage')
    for port in resolved['ports']:
        for side in ('positive', 'negative'):
            port[side+'_object_ids'] = list(dict.fromkeys(
                name for original in port[side+'_object_ids'] for name in primitive_to_bodies[original]))
    resolved['qualification'] = dict(status='unqualified', blockers=deepcopy(descriptor['limitations']))
    return resolved, dict(objects=provenance, background_volume_accounting=accounting,
        original_conductor_primitive_count=len(originals), conductor_union_count=len(contract['conductor_unions']),
        conductor_fragment_count=len(conductors), background_fragment_count=len(backgrounds),
        all_finite_material_volumes_disjoint=True, material_priority='finite_conductor_replaces_background_once',
        epi_electrode_replacement_um3=deepcopy(descriptor['material_volume_um3']),
        artificial_compact_vacuum_added=False, independent_physical_reference_identified=False)


def _cap_sheet(simir, identifier, corners, axis):
    points = np.asarray(corners, float)
    low, high = points.min(axis=0), points.max(axis=0)
    if (points.shape != (4, 3) or not np.isfinite(points).all()
            or type(axis) is not int or axis not in range(3)
            or low[axis] != high[axis] or np.count_nonzero(high > low) != 2):
        raise ValueError('Exact axis-aligned finite conditional cap rectangle required')
    axes = ((1, 2), (2, 0), (0, 1))[axis]
    # Reuse the established lowerer's explicit unrotated frame structure; no
    # new dependency edge into the legacy simulation package is introduced.
    frame = deepcopy(next(frame for frame in simir['frames'] if frame['id'] != 'world'))
    frame['id'] = 'frame_'+identifier
    frame['transform']['translation'] = ((low+high)/2).tolist()
    frame['transform']['rotation']['value'] = [0, 0, 0]
    simir['frames'].append(frame)
    simir['nodes'].append(dict(id=identifier, kind='object', label=identifier,
        semantic_tags=['conditional_floating_contact'], frame=frame['id'],
        geometry=dict(kind='plane', parameters=dict(size=[float(high[i]-low[i]) for i in axes],
            orientation=('YZ', 'ZX', 'XY')[axis])), material_slots=[]))
    simir['boundaries'].append(dict(id='pec_'+identifier, kind='pec', target=identifier,
        properties=dict(assignment='object', source_semantics='Finite floating contact: tangential E zero, no voltage or global ground assigned.')))
    simir['studies'][0]['target_nodes'].append(identifier)


def build_conditional_hfss_request(scene, descriptor, *, created_at, frequencies_hz,
        adaptive_frequency_hz, maximum_passes, local_max_length_um, source_basis_id,
        memory_budget_bytes=256*2**20, mesh_policy=None, checkpoint=None,
        partition_profile=None, pdk_root=None):
    """Return source-bound SimIR and manifests, without translating or launching.

    The original source scene remains in ``binding``. The derived box scene is
    an exact representation of its separate conditional descriptor, never a
    replacement calibrated physical scene. Consumers must validate/assess the
    final SimIR (including PEC caps) before any separately admitted translation.
    """
    if type(memory_budget_bytes) is not int or not 0 < memory_budget_bytes <= 256*2**20:
        raise ValueError('Explicit conditional lowering budget at most256MiB required')
    routing = descriptor.get('member') == hfss60_mesh_policy.ROUTING_MEMBER
    if descriptor.get('member') not in (hfss60_mesh_policy.MEMBER, hfss60_mesh_policy.ROUTING_MEMBER):
        raise ValueError('Only exact S1 or routing-v2 conditional HFSS members are supported')
    binding_options = {}
    if routing:
        if (partition_profile != ROUTING_PARTITION_PROFILE or pdk_root is None
                or mesh_policy != hfss60_mesh_policy.ROUTING_POLICY_ID):
            raise ValueError('Explicit routing-v2 partition, region mesh and original PDK required')
        root = Path(pdk_root)
        if not root.is_absolute() or not root.is_dir():
            raise ValueError('Explicit existing absolute original PDK root required')
        pdk_root = str(root.resolve())
        binding_options['pdk_root'] = pdk_root
    elif partition_profile is not None or pdk_root is not None:
        raise ValueError('Original S1 defaults do not accept routing partition or PDK overrides')
    if mesh_policy is not None and mesh_policy != (hfss60_mesh_policy.ROUTING_POLICY_ID if routing else hfss60_mesh_policy.POLICY_ID):
        raise ValueError('Explicit supported conditional numerical mesh policy required')
    contract = compile_contact_contract(descriptor, scene, frequency_hz=adaptive_frequency_hz,
        memory_budget_bytes=memory_budget_bytes, checkpoint=checkpoint, **binding_options)
    if tuple(port['id'] for port in descriptor['ports']) != S1_SOURCE_IDS:
        raise ValueError('Exact full-S1 sixteen-port source order required')
    resolved, material_manifest = _conditional_geometry(scene, descriptor, contract, checkpoint,
        maximum_fragments=ROUTING_MAX_FRAGMENTS if routing else MAX_FRAGMENTS)
    options = dict(created_at=created_at, frequencies_hz=list(frequencies_hz),
        adaptive_frequency_hz=adaptive_frequency_hz, maximum_passes=maximum_passes,
        local_max_length_um=local_max_length_um, source_basis_id=source_basis_id,
        memory_budget_bytes=memory_budget_bytes)
    if mesh_policy is not None:
        options['mesh_policy'] = mesh_policy
    if routing:
        options.update(partition_profile=partition_profile, pdk_root=pdk_root)
    request = hfss60.build_hfss_request(resolved,
        **{key: value for key, value in options.items() if key not in ('memory_budget_bytes','mesh_policy','partition_profile','pdk_root')})
    simir = request['simir']
    material_sharing = _share_identical_material_definitions(simir)
    caps = []
    for index, (name, cap) in enumerate(descriptor['unique_caps'].items()):
        if checkpoint:
            checkpoint()
        identifier = 'conditional_cap_'+str(index)
        _cap_sheet(simir, identifier, cap['corners_um'], cap['normal_axis'])
        caps.append(dict(contact_id=name, node_id=identifier, boundary_id='pec_'+identifier,
            original_primitive_id=cap['object_id'], corners_um=deepcopy(cap['corners_um']),
            normal_axis=cap['normal_axis'], normal_sign=cap['normal_sign'],
            source_ids=deepcopy(cap['source_ids']), grounded=False, voltage_fixed=False,
            added_material=False, condition='tangential_E_zero', physical_reference_qualified=False))
    if len(caps) != 26:
        raise ValueError('Complete26 finite floating contacts required')
    simir['metadata']['rfic60_conditional'] = dict(member=descriptor['member'],
        purpose=PURPOSE, source_candidate_id=scene['candidate_id'],
        original_source_incidence=deepcopy(descriptor['source_incidence']),
        cap_manifest=deepcopy(caps), display_masks=deepcopy(descriptor['display_masks']),
        background_policy=descriptor['background_policy'],
        physical_qualification=False, production_admission=False,
        finite_volume_conductors=True, surface_impedance_substitution=False,
        material_definition_sharing=material_sharing)
    if routing:
        simir['metadata']['rfic60_conditional'].update(partition_profile=partition_profile,
            maximum_finite_fragments=ROUTING_MAX_FRAGMENTS, original_pdk_root=pdk_root)
    if mesh_policy is not None:
        mesh_binding = dict(scene=scene, descriptor=descriptor, pdk_root=pdk_root) if routing else None
        simir = hfss60_mesh_policy.apply_region_policy(simir, policy_id=mesh_policy, routing_binding=mesh_binding)
    blockers = [
        'This static request is not a bounded native request; explicit conditional_diagnostic controls and an owned lifecycle allocation are required.',
        'The conditional native extension must reconstruct the original descriptor and independently read all26 cap sheets/assignments, material domains and16 sources; no successful pilot is claimed here.',
        'Final SimIR schema and adapter assessment including cap sheets must pass before translation.',
        'Fresh v242 runtime/license/session/resource admission and mesh size pilot required before solve.',
        'Conditional substrate reference, finite-volume conductor refinement and source normalization remain unqualified.']
    return dict(schema=SCHEMA, purpose=PURPOSE, binding=conditional_binding(scene, descriptor, **binding_options),
        simir=simir, geometry_manifest=request['geometry_manifest'], material_manifest=material_manifest,
        cap_manifest=caps, port_manifest=request['port_manifest'], lowering_options=options,
        base_adapter_losses=request['adapter_losses'], final_adapter_assessment_performed=False,
        native_input_qualified=False, native_execution_admitted=False, native_execution_verified=False,
        contained_runner_compatible=False, native_input_blockers=blockers,
        source_basis_id=source_basis_id, physical_qualification=False, production_admission=False)


def validate_conditional_hfss_request(request, *, require_native=False, checkpoint=None):
    """Reconstruct static source content and refuse every current native path."""
    if (not isinstance(request, dict) or request.get('schema') != SCHEMA
            or request.get('purpose') != PURPOSE):
        raise ValueError('Exact conditional diagnostic HFSS request required')
    descriptor = request['binding']['conditional_interface']
    rebuilt = build_conditional_hfss_request(descriptor['source_scene'], descriptor,
        **request['lowering_options'], checkpoint=checkpoint)
    if request != rebuilt:
        raise ValueError('Conditional HFSS request differs from original source reconstruction')
    if require_native:
        raise ValueError('Conditional HFSS static request requires explicit bounded conditional native controls and admission')
    return request
