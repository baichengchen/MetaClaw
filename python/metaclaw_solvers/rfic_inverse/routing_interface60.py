"""Explicit conditional charts for the closed distributed-access candidate.

The original three engineering bulk electrodes remain assumptions. Their Q1
chart moves with the actual E access. No old cap, calibration or response is
inherited, and the descriptor has no physical/native admission authority.
"""
from copy import deepcopy

import numpy as np

from .conditional_interface60 import _admit_tree,_exact,_compile_interface,_BULK,_box,MEMBER as ORIGINAL_POLICY
from .routing60 import validate_routing_source,validate_routing_bias_source,PDK_ROOT,FAMILY_V2

MEMBER='routing-distributed-access-transparent-halo0p5-depth1-v1'
MEMBER_V2='routing-distributed-access-transparent-halo0p5-depth1-v2'


def _prepare_routing_geometry(scene,*,memory_budget_bytes,pdk_root=PDK_ROOT):
    if 'bias_trial' in scene:
        validate_routing_bias_source(scene,memory_budget_bytes=memory_budget_bytes,pdk_root=pdk_root)
    else:
        validate_routing_source(scene,memory_budget_bytes=memory_budget_bytes,pdk_root=pdk_root)
    ports=deepcopy(scene['ports'])
    by={p['id']:p for p in ports}
    for name,positive,width in [('B__E',[138.515,84.5,1.46],1.),('C__E',[141.235,76.75,1.46],16.5)]:
        negative=[138.99,positive[1],2.];w=[0.,width,0.]
        q=[negative,positive,[positive[k]+w[k] for k in range(3)],
           [negative[k]+w[k] for k in range(3)]]
        n=np.cross(np.asarray(positive)-negative,w);n=n/np.linalg.norm(n)
        by[name].update(aperture_um=q,integration_line_um=[negative,positive],
            reference_plane=dict(origin_um=list(negative),normal=n.tolist()))
    bulk=deepcopy(_BULK)
    bulk['Q1']=('Q1_BN',[138.99,85.,2.],[138.99,85.,0.])
    return ports,bulk,{'Q1':[0.,.1,0.]}


def _distributed_caps(caps,ports,bodies):
    """Bind the complete exterior pin-side faces, not narrow corner patches."""
    result=deepcopy(caps)
    for node,side in [('B',1),('C',0),('E',1)]:
        cap=result[node];body=bodies[cap['object_id']];b=_box(body);x=b[3] if side else b[0]
        corners=[[x,b[1],b[2]],[x,b[4],b[2]],[x,b[4],b[5]],[x,b[1],b[5]]]
        cap.update(corners_um=corners,normal_axis=0,normal_sign=1 if side else -1)
        # Every chart edge touching this node must lie on this complete face.
        for port in ports:
            for sign,ids in [('negative',(0,3)),('positive',(1,2))]:
                if port[sign+'_node']!=node:continue
                for i in ids:
                    q=port['aperture_um'][i]
                    if abs(q[0]-x)>1e-12 or not b[1]-1e-12<=q[1]<=b[4]+1e-12 or not b[2]-1e-12<=q[2]<=b[5]+1e-12:
                        raise ValueError('Distributed chart edge leaves the actual full pin-side cap')
    values=list(result.values())
    for i,a in enumerate(values):
        aa=np.asarray(a['corners_um'])
        for b in values[:i]:
            bb=np.asarray(b['corners_um'])
            if np.all(aa.min(0)<=bb.max(0)) and np.all(bb.min(0)<=aa.max(0)):
                raise ValueError('Distributed finite cap patches touch or overlap')
    return result


def compile_routing_interface(scene,*,memory_budget_bytes=256*2**20,pdk_root=PDK_ROOT):
    record=_compile_interface(scene,memory_budget_bytes=memory_budget_bytes,_routing=True,pdk_root=pdk_root)
    record['member']=MEMBER_V2 if scene['family_id']==FAMILY_V2 else MEMBER
    record['interface_policy_revision']=ORIGINAL_POLICY
    record['routing_reference_policy']=dict(changed_metal_sources=['B__E','C__E'],
        changed_bulk_source='Q1_BN__E',E_face='full_actual_left_pin_side_at_new_Metal2_right_face',
        Q1_cap_policy='complete_B_C_E_exterior_pin_side_faces',
        chart_widths_um={'B__E':1.,'C__E':16.5,'Q1_BN__E':.1},
        new_geometry_source_charts=True,old_caps_inherited=False,
        all_original_compact_polygons_preserved=True,physical_reference_qualified=False,
        calibration_required='Distributed access and reference transfer require new candidate-specific calibration')
    record['cap_policy']['face']='explicit_full_Q1_pin_side_faces_else_original_corner_policy'
    if 'bias_trial' in scene:
        record['bias_source_binding']=dict(trial_id=scene['candidate_id'],
            geometry_candidate_id=scene['bias_trial']['geometry_candidate_id'],
            base_supply_V=scene['bias']['base_bias_supply_V'],static_solution_inherited=False,
            accepted_bias=False,physical_qualification=False)
    return record


def validate_routing_interface(record,scene,*,memory_budget_bytes=256*2**20,pdk_root=PDK_ROOT):
    _admit_tree(record,memory_budget_bytes)
    if not _exact(record,compile_routing_interface(scene,memory_budget_bytes=memory_budget_bytes,pdk_root=pdk_root)):
        raise ValueError('Routing descriptor differs from complete source/face reconstruction')
    return record
