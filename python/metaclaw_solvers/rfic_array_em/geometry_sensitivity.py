"""Canonical geometry proposals with fixed circuit/EM reference planes.

These are previews, never solver results or authoritative campaign commits.
The runtime must apply each returned transaction to its selected revision.
"""
from math import isfinite
import numpy as np
from metaclaw_core.rfdesign import apply_transaction, generate_physical
from metaclaw_core.rfdesign.design import effective_parameters
from metaclaw_core.rfdesign.technology import to_grid
from .preparation import lower_aperture


def patch_length_proposal(project, *, channel, relative_step, created_at):
    if type(channel) is not int or not 0<=channel<16:
        raise ValueError('Canonical channel index required')
    if not isfinite(relative_step) or not 0<abs(relative_step)<=.01:
        raise ValueError('Nonzero patch-length step at most one percent required')
    ant=f'ant_ch_{channel:02d}';feed=f'feed_ch_{channel:02d}'
    rad=effective_parameters(project['design'],'master_radiator',ant)
    fd=effective_parameters(project['design'],'master_feed',feed)
    geometry=generate_physical(project);grid=geometry['fabrication_grid_m']
    half0=to_grid(rad['patch_length']/2,grid)*grid
    half1=to_grid(rad['patch_length']*(1+relative_step)/2,grid)*grid
    delta=half1-half0
    if abs(delta)<grid/2:raise ValueError('Patch step vanishes on fabrication grid')
    values=[(ant,'patch_length',2*half1),(feed,'feed_length',to_grid(fd['feed_length'],grid)*grid-delta),
            (feed,'port_offset',to_grid(fd['port_offset'],grid)*grid-delta)]
    transaction={'expected_revision_id':project['revision']['design_revision_id'],
        'idempotency_key':f'preview-length-{channel}-{round(half1/grid)}',
        'operations':[{'op':'set_parameter','scope':'instance','entity_id':entity,
            'parameter':parameter,'value':{'value':value,'unit':'m'}} for entity,parameter,value in values]}
    result=apply_transaction(project,transaction)
    if result['status']!='applied':raise ValueError('Geometry proposal rejected: '+str(result))
    before=lower_aperture(project,created_at=created_at)
    after=lower_aperture(result['project'],created_at=created_at)
    if not before['source_valid'] or not after['source_valid']:
        raise ValueError('Geometry lowering failed')
    a,b=before['simir'],after['simir']
    # Exact IDs and all numerical endpoint coordinates must remain bound.
    if len(a['excitations'])!=len(b['excitations']):raise ValueError('Port roster changed')
    for old,new in zip(a['excitations'],b['excitations']):
        if old['id']!=new['id']:raise ValueError('Port identity changed')
        for end in ('start','end'):
            if not np.allclose(old['waveform']['integration_line'][end],new['waveform']['integration_line'][end],rtol=0,atol=1e-10):
                raise ValueError('Port reference plane moved')
    def bounds(source):
        frames={f['id']:f['transform'] for f in source['frames']}
        return {n['label']:(n['geometry'],frames[n['frame']]) for n in source['nodes']}
    left,right=bounds(a),bounds(b)
    changed=[key for key in left if left[key]!=right[key]]
    allowed={f'shape.{ant}.patch',f'shape.{feed}.trace_antenna_side'}
    if set(changed)!=allowed:raise ValueError('Change escapes intended patch/feed partition: '+str(changed))
    return {'schema':'metahz.rfdesign-geometry-sensitivity-preview/v1','created_at':created_at,
        'base_revision_id':transaction['expected_revision_id'],'transaction':transaction,
        'channel':channel,'realized_patch_length_step_m':2*delta,
        'reference_planes_unchanged':True,'changed_aperture_shape_ids':changed,
        'authoritative_commit':False,'solve_performed':False,'baseline_convergence_required':True,
        'preview_project':result['project']}
