"""S1 SI contact/union contract and order-neutral native-mesh binding.

Neither entrypoint assembles an electromagnetic operator or runs a solver.
"""
from __future__ import annotations

from copy import deepcopy
from decimal import Decimal
import math

from .conditional_interface60 import (
    _admit_tree, _box, _exact, _overlap, _real, _subtract, _volume,
    validate_conditional_interface,
)
from .fem_shared_contacts60 import VACUUM_EPSILON_F_M, VACUUM_MU_H_M

SCHEMA = 'metahz.rfic60-conditional-material-contact-contract/1'
_MAX_PRIMITIVES = 512
_MAX_FRAGMENTS = 4096
ROUTING_MEMBER = 'routing-distributed-access-transparent-halo0p5-depth1-v1'
ROUTING_MEMBERS = (ROUTING_MEMBER, 'routing-distributed-access-transparent-halo0p5-depth1-v2')
ROUTING_UNION_PROFILE = 'routing_distributed_access_union_v1'


def _union_ceiling(profile):
    if profile == 'default':
        return _MAX_PRIMITIVES, _MAX_FRAGMENTS
    if profile == ROUTING_UNION_PROFILE:
        return 1024, 16384
    raise ValueError('Unknown explicit conductor-union profile')


def _material(body, role):
    """Only the currently implemented constant, real, zero-loss-tangent law."""
    tangent=_real(body.get('loss_tangent',0.))
    if tangent!=0.:
        raise ValueError('Nonzero loss tangent requires a separately admitted constitutive conversion')
    er=_real(body['relative_permittivity']);mr=_real(body.get('relative_permeability',1.))
    sigma=_real(body['conductivity_S_m'])
    if er<=0 or mr<=0 or sigma<0 or role=='conductor' and sigma<=0:
        raise ValueError('Positive epsilon/mu and admitted finite conductivity required')
    epsilon=er*VACUUM_EPSILON_F_M;mu=mr*VACUUM_MU_H_M
    if not all(math.isfinite(x) and x>0 for x in (epsilon,mu)):
        raise ValueError('Representable SI constitutive coefficients required')
    return dict(role=role,epsilon_F_m=epsilon,mu_H_m=mu,sigma_S_m=sigma)


def _si_points(points):
    result=[[_real(x)*1e-6 for x in p] for p in points]
    if any(not math.isfinite(x) for p in result for x in p):raise ValueError('Finite SI geometry required')
    return result


def _union_components(primitives, *, checkpoint=None, profile='default'):
    """Disjoint exact box unions; preserve every contributing primitive ID.

    Positive-volume overlap connects equal-material primitives. Merely touching
    or disconnected equal-material bodies remain separate components. These
    components are material identities, never scalar electrical node mergers.
    The boxes are a constructive set union, not a component bounding box.
    """
    primitive_ceiling,fragment_ceiling=_union_ceiling(profile)
    if not 1<=len(primitives)<=primitive_ceiling:raise ValueError('Bounded primitive roster required')
    ids=[p['object_id'] for p in primitives]
    if len(set(ids))!=len(ids):raise ValueError('Distinct original primitive IDs required')
    boxes=[_box(p) for p in primitives];materials=[_material(p,'conductor') for p in primitives]
    parent=list(range(len(ids)));positive_pairs=[]
    def find(i):
        while parent[i]!=i:i=parent[i]
        return i
    for i,a in enumerate(boxes):
        if checkpoint:checkpoint()
        for j,b in enumerate(boxes[:i]):
            if not _overlap(a,b):continue
            if materials[i]!=materials[j]:raise ValueError('Different-material positive conductor overlap')
            left,right=find(i),find(j);parent[max(left,right)]=min(left,right)
            positive_pairs.append([ids[j],ids[i]])
    groups={}
    for i in range(len(ids)):groups.setdefault(find(i),[]).append(i)
    result=[];total_fragments=0
    for number,indices in enumerate(groups.values()):
        disjoint=[]
        for i in indices:
            if checkpoint:checkpoint()
            pending=[boxes[i]]
            for previous in disjoint:
                pending=[piece for b in pending for piece in _subtract(b,previous)]
                if len(pending)+len(disjoint)+total_fragments>fragment_ceiling:
                    raise MemoryError('Exact union fragment ceiling exceeded before mesh construction')
            disjoint.extend(pending)
        total_fragments+=len(disjoint)
        if total_fragments>fragment_ceiling:raise MemoryError('Exact union fragment ceiling exceeded')
        if any(_overlap(a,b) for i,a in enumerate(disjoint) for b in disjoint[:i]):
            raise ValueError('Constructed material union has overlapping fragments')
        # Independent constructive containment: no original source primitive
        # is omitted, including a primitive fully contained in an earlier one.
        for i in indices:
            remaining=[boxes[i]]
            for piece in disjoint:
                remaining=[p for b in remaining for p in _subtract(b,piece)]
                if len(remaining)>fragment_ceiling:raise MemoryError('Union coverage workspace cap')
            if remaining:raise ValueError('Union lost part of an original primitive')
        result.append(dict(id=f'conditional_union:{number:03d}',
            primitive_ids=[ids[i] for i in indices],geometry_operation='exact_set_union',
            disjoint_boxes_um=deepcopy(disjoint),disjoint_boxes_m=[[x*1e-6 for x in b] for b in disjoint],
            volume_um3=str(sum((_volume(b) for b in disjoint),Decimal(0))),
            material=materials[indices[0]],electrical_nodes_identified=False))
    return result,positive_pairs


def compile_contact_contract(descriptor, original_scene, *, frequency_hz,
                             memory_budget_bytes=256*2**20, checkpoint=None, pdk_root=None):
    """Convert a revalidated conditional descriptor to exact source input data.

    This is not ``apply_material_contacts``: that API additionally requires an
    actual conforming mesh, disjoint region labels and all cap/source triangles.
    Original primitive IDs are kept apart from future disjoint mesh-region IDs.
    """
    _admit_tree(descriptor,memory_budget_bytes)
    _admit_tree(original_scene,memory_budget_bytes)
    frequency=_real(frequency_hz)
    if frequency<=0 or not math.isfinite(2*math.pi*frequency):
        raise ValueError('Finite positive representable frequency required')
    if checkpoint:checkpoint()
    binding={} if pdk_root is None else dict(pdk_root=pdk_root)
    validate_conditional_interface(descriptor,original_scene,memory_budget_bytes=memory_budget_bytes,**binding)
    if checkpoint:checkpoint()
    primitives=descriptor['external_conductors']+descriptor['numerical_electrodes']
    profile='default'
    if descriptor['member'] in ROUTING_MEMBERS:
        # The family validator above reconstructs every physical object. This
        # is a separate closed allowance; the original S1 count stays exact.
        if len(descriptor['external_conductors'])!=875 or len(descriptor['numerical_electrodes'])!=3:
            raise ValueError('Complete routing875external plus3bulk primitive provenance required')
        profile=ROUTING_UNION_PROFILE
    elif len(primitives)!=241:
        raise ValueError('Complete original241primitive provenance required')
    unions,pairs=_union_components(primitives,checkpoint=checkpoint,profile=profile)
    by_primitive={identity:g['id'] for g in unions for identity in g['primitive_ids']}
    primitive_records=[]
    for p in primitives:
        primitive_records.append(dict(id=p['object_id'],original=deepcopy(p),bounds_um=_box(p),
            bounds_m=[x*1e-6 for x in _box(p)],union_component_id=by_primitive[p['object_id']],
            material=_material(p,'conductor')))
    backgrounds=[]
    for p in descriptor['background_fragments']:
        if checkpoint:checkpoint()
        role='semiconductor' if p.get('material') in ('Substrate','EPI') else 'dielectric'
        backgrounds.append(dict(id=p['object_id'],original=deepcopy(p),bounds_um=_box(p),
            bounds_m=[x*1e-6 for x in _box(p)],material=_material(p,role),
            conductor_replaces_background_once=True))
    contacts=[];cap_bindings=[]
    for node,cap in descriptor['unique_caps'].items():
        contacts.append(dict(id=node,object_id=by_primitive[cap['object_id']],
            corners_m=_si_points(cap['corners_um']),condition='tangential_E_zero',
            potential='independent_floating_unknown',grounded=False,voltage_fixed=False))
        cap_bindings.append(dict(cap_id=node,original_primitive_id=cap['object_id'],
            union_component_id=by_primitive[cap['object_id']],original_corners_um=deepcopy(cap['corners_um']),
            required_conductor_side='Each actual cap-side cell fragment includes this original primitive',
            required_opposite_side='Admitted background; no cap on internal same-material union interface',
            mesh_containment_verified=False))
    sources=[];source_bindings=[]
    for p in descriptor['ports']:
        corners=[p['aperture_um'][i] for i in (0,3,2,1)]
        sources.append(dict(id=p['id'],corners_m=_si_points(corners),negative_contact=p['negative_node'],positive_contact=p['positive_node']))
        source_bindings.append(dict(source_id=p['id'],original_aperture_um=deepcopy(p['aperture_um']),
            original_integration_line_um=deepcopy(p['integration_line_um']),corner_permutation=[0,3,2,1],
            coordinate_scale_m_per_um=1e-6,normalization=p['normalization'],current_direction=p['current_direction']))
    return dict(schema=SCHEMA,source_candidate_id=original_scene['candidate_id'],conditional_member=descriptor['member'],
        # Retained explicit data, not hashes or inferred receipt equivalence.
        independently_supplied_descriptor=deepcopy(descriptor),frequency_hz=frequency,
        constants=dict(epsilon_0_F_m=VACUUM_EPSILON_F_M,mu_0_H_m=VACUUM_MU_H_M,
            source='Existing FEM contact_fixture60 physical vacuum convention'),
        primitive_provenance=primitive_records,conductor_unions=unions,positive_overlap_pairs=pairs,
        background_primitives=backgrounds,domain=deepcopy(original_scene['domain']),
        domain_vacuum_remainder=dict(role='vacuum',epsilon_F_m=VACUUM_EPSILON_F_M,
            mu_H_m=VACUUM_MU_H_M,sigma_S_m=0.,definition='Inside exact domain outside all declared backgrounds/conductor unions'),
        contacts=contacts,cap_primitive_bindings=cap_bindings,sources=sources,source_bindings=source_bindings,
        compact_devices=deepcopy(descriptor['compact_devices']),display_masks=deepcopy(descriptor['display_masks']),
        geometric_pin_offsets=deepcopy(descriptor['geometric_pin_offsets']),
        mesh_region_catalog=None,cell_region_ids=None,mesh_geometry_verified=False,
        native_execution=False,physical_qualification=False,production_admission=False,
        continuum_source_lifting_verified=False,discrete_load_rank_verified=False,native_current_rank_verified=False,
        limitations=deepcopy(descriptor['limitations'])+[
            'Union component IDs are prospective material identities, not an admitted mesh-region catalog',
            'Actual fragment contributor maps, original element/face arrays and geometric readback remain required',
            'Frequency is a declared source input; model/material-band qualification is not inferred'])


def validate_contact_contract(record, descriptor, original_scene, *, memory_budget_bytes=256*2**20, checkpoint=None, pdk_root=None):
    _admit_tree(record,memory_budget_bytes)
    expected=compile_contact_contract(descriptor,original_scene,frequency_hz=record.get('frequency_hz'),
        memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint,pdk_root=pdk_root)
    if not _exact(record,expected):raise ValueError('SI contact contract differs from exact source recomputation')
    return record


def bind_candidate_mesh(raw_arrays, cad, contract, descriptor, original_scene, *,
                        memory_budget_bytes, checkpoint=None, pdk_root=None):
    """Reconstruct complete S1 Maxwell input from original native geometry.

    The named structural mesh profile is explicit; legacy assembly policies
    remain unchanged. Geometry, material ownership, cap contributor identities
    and every two-sided sheet are revalidated, never admitted from ready flags.
    Returned coefficients do not depend on a chosen finite-element order.
    Compact interiors, actual excitation rank and physical interface accuracy
    retain their existing, separate qualification requirements.
    """
    import numpy as np
    from . import conditional_mesh60
    from .fem_apf60 import S1_SOURCE_IDS

    routing=descriptor.get('member') in ROUTING_MEMBERS
    ceiling=16*2**30 if routing else 8*2**30
    if type(memory_budget_bytes) is not int or not 0 < memory_budget_bytes <= ceiling:
        raise ValueError('Explicit family-bounded Maxwell binding budget required')
    policy = conditional_mesh60.policy_for_profile(
        conditional_mesh60.ROUTING_PROFILE if routing else conditional_mesh60.FULL_S1_PROFILE,
        memory_budget_bytes=memory_budget_bytes)
    # Header admission precedes original geometry inspection and allocation.
    for name, width in (('nodes_um', 3), ('tetrahedra', 4), ('surface_triangles', 3)):
        value = raw_arrays.get(name) if type(raw_arrays) is dict else None
        if not isinstance(value, np.ndarray) or value.ndim != 2 or value.shape[1] != width:
            raise ValueError('Original native mesh array headers required')
    nn, nt, ns = (len(raw_arrays[n]) for n in ('nodes_um', 'tetrahedra', 'surface_triangles'))
    mesh_peak = conditional_mesh60.estimate_readback_bytes(nn, nt, ns, policy=policy)
    # Reserve complete owned node/cell/coefficient/code banks, every retained
    # finite-face array and exterior copy; no million-entry Python ID strings.
    binding_reserve = nn*24 + nt*(32+24+4) + ns*256 + 64*2**20
    if mesh_peak + binding_reserve > memory_budget_bytes:
        raise MemoryError('Combined original mesh and Maxwell binding admission')
    mesh_policy = dict(policy, memory_budget_bytes=memory_budget_bytes-binding_reserve)
    mesh = conditional_mesh60.validate_mesh(raw_arrays, cad, contract, descriptor,
        original_scene, policy=mesh_policy, checkpoint=checkpoint,pdk_root=pdk_root)
    cids = tuple(c['id'] for c in contract['contacts'])
    sids = tuple(s['id'] for s in contract['sources'])
    if cids != tuple(descriptor['unique_caps']) or len(cids) != 26 or sids != S1_SOURCE_IDS:
        raise ValueError('Original ordered26caps and16S1sources required')
    expected = {'cap:'+c for c in cids} | {'source:'+s for s in sids}
    if set(mesh['finite_face_arrays']) != expected:
        raise ValueError('Complete original cap/source triangle banks required')
    # Exact incidence and graph independence are topology facts, not a claim
    # that discretized EM sources or measured currents are independent.
    incidence = np.zeros((26, 16), dtype=np.int64)
    position = {name: i for i, name in enumerate(cids)}
    parent = list(range(26))
    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for j, source in enumerate(contract['sources']):
        a, b = position[source['negative_contact']], position[source['positive_contact']]
        left, right = root(a), root(b)
        if left == right:
            raise ValueError('S1 source incidence must have16independent columns')
        parent[right] = left
        incidence[a, j] = -1
        incidence[b, j] = 1
    if not np.array_equal(incidence, np.asarray(descriptor['source_incidence'])):
        raise ValueError('Original signed source incidence changed')
    arrays = mesh['arrays']; ids = tuple(mesh['region_ids'])
    codes = arrays['cell_region_codes']
    catalog = mesh['region_catalog']
    coefficients = {}
    for name in ('epsilon_F_m', 'mu_H_m', 'sigma_S_m'):
        if checkpoint:
            checkpoint()
        bank = np.array([catalog[i][name] for i in ids], dtype=np.float64)
        coefficients[name] = bank[codes]
    def owned(value):
        result = np.array(value, copy=True)
        result.flags.writeable = False
        return result
    output_arrays = {name: owned(arrays[name]) for name in
        ('nodes_m', 'tetrahedra', 'cell_region_codes', 'outer_radiation_triangles',
         'outer_radiation_owner_cells', 'outer_radiation_outward_normals')}
    for value in coefficients.values():
        value.flags.writeable = False
    incidence.flags.writeable = False
    faces = {name: {key: owned(value) for key, value in row.items()}
             for name, row in mesh['finite_face_arrays'].items()}
    return dict(schema='metahz.rfic60-bound-maxwell-input/1',
        candidate_id=original_scene['candidate_id'], conditional_member=descriptor['member'],
        frequency_hz=contract['frequency_hz'], arrays=output_arrays, coefficients=coefficients,
        region_ids=ids, region_catalog=deepcopy(catalog), finite_face_arrays=faces,
        contacts=deepcopy(contract['contacts']), sources=deepcopy(contract['sources']),
        source_bindings=deepcopy(contract['source_bindings']),
        cap_primitive_bindings=deepcopy(contract['cap_primitive_bindings']),
        contact_ids=cids, source_ids=sids, source_incidence=incidence, incidence_rank=16,
        compact_devices=deepcopy(contract['compact_devices']),
        mesh_readback={k: deepcopy(mesh[k]) for k in ('counts', 'volume_checks',
            'original_contributor_checks', 'surface_checks', 'finite_faces', 'exterior_checks',
            'minimum_determinant_over_diameter_cubed')},
        estimated_combined_workspace_bytes=mesh_peak+binding_reserve,
        polynomial_order=None, exterior='radiation', boundary_operator_applied=False,
        source_load_rank_verified=False, current_rank_verified=False,
        maxwell_execution=False, mesh_refinement_verified=False,
        physical_interface_qualified=False, production_admission=False)
